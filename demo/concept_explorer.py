"""Concept explorer: browse a CBM's per-pixel concept predictions for one image.

Pick concepts in the tree (taxonomy by lineage; morphology, health and auxiliary lists). One concept shows its
probability map (optionally binarized at the threshold); several are layered: taxonomy/auxiliary as a fill
(finest selected rank first), morphology as hatches (overlapping concepts combine their hatches), bleached as a
stipple, live by dimming the rest, and rules (concept expressions) as outlines. MERMAID classes replace the fill.
Click the image to inspect a pixel. See ``explorer_core.py`` for the rendering rules.

Run locally from the repo root (DINOv3 weights come from the HF cache)::

    HF_HOME=/path/to/hf-cache HF_HUB_OFFLINE=1 .venv/bin/python demo/concept_explorer.py \\
        --checkpoint /path/to/cbm_final_resmixed/model_step50000 \\
        --model-config experiments/model_comparison/configs/model_config_cbm_dpt_lora_vitl_768.yaml
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

_DEMO_DIR = Path(__file__).resolve().parent
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

from explorer_core import (  # noqa: E402
    ADD,
    GROUP_TAXONOMY,
    PRESENT_MIN_FRACTION,
    REMOVE,
    ConceptCatalog,
    MaskEdit,
    ViewInputs,
    ancestor_lifts,
    compose_edit_view,
    compose_view,
    legend_html,
    pixel_readout_html,
    rule_atoms,
    taxonomy_colors,
    write_masks_zip,
)
from inference import (  # noqa: E402
    DemoArtifacts,
    build_model,
    build_transforms,
    default_taxonomy_csv,
    load_artifacts,
    predict,
    preprocess,
)
from sam_editor import DEFAULT_SAM_MODEL, SamImage, SamSegmenter  # noqa: E402

from mermaidseg.model.concept_expr import ConceptExpressionError, parse  # noqa: E402

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 0.5
DEFAULT_OPACITY = 0.6
DEFAULT_DISPLAY_MAX_SIDE = 1024
EXAMPLE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".bmp"})
EDIT_IDLE = "*Not editing.*"


# --------------------------------------------------------------------------- #
# Prediction state (one per session).
# --------------------------------------------------------------------------- #
@dataclass
class Prediction:
    """One image's predictions plus the user's SAM-edited concept masks.

    Edits are display-resolution masks that replace the concept's map (1 inside, 0 outside); every ancestor of an
    edited concept gets ``max(its map, edited pixels)``. These effective maps feed everything: views, coverage, the
    pixel readout, and the MERMAID classes (re-computed by running the class head on the effective concepts).
    """

    rgb: NDArray[np.uint8]  # display image (H, W, 3)
    concept_probs: torch.Tensor  # (C, h, w) float16 at model resolution, on the model device
    class_probs: torch.Tensor  # (K, h, w) float16 at model resolution
    classify: Callable[
        [torch.Tensor], torch.Tensor
    ]  # (1, C, h, w) concepts -> (1, K, h, w) class logits
    edits: dict[str, NDArray[np.bool_]] = field(default_factory=dict)
    overrides: dict[int, torch.Tensor] = field(
        default_factory=dict
    )  # channel -> (H, W) effective map
    edit_info: dict[str, dict[str, object]] = field(
        default_factory=dict
    )  # how each saved mask was made
    image_name: str = ""
    sam_image: SamImage | None = None
    _class_cache: torch.Tensor | None = None

    @property
    def display_hw(self) -> tuple[int, int]:
        return self.rgb.shape[0], self.rgb.shape[1]

    def _upsample(self, channels: list[int]) -> torch.Tensor:
        sel = self.concept_probs[channels].float()[None]
        return F.interpolate(sel, size=self.display_hw, mode="bilinear", align_corners=False)[0]

    def set_edits(self, catalog: ConceptCatalog, edits: dict[str, NDArray[np.bool_]]) -> None:
        self.edits = dict(edits)
        dev = self.concept_probs.device
        masks = {n: torch.from_numpy(m).to(dev, torch.float32) for n, m in self.edits.items()}
        lifts = {
            n: torch.from_numpy(m).to(dev, torch.float32)
            for n, m in ancestor_lifts(catalog, self.edits).items()
        }
        self.overrides = {}
        for name in set(masks) | set(lifts):
            idx = catalog.index[name]
            eff = masks[name] if name in masks else self._upsample([idx])[0].clamp_(0, 1)
            if name in lifts:
                eff = torch.maximum(eff, lifts[name])
            self.overrides[idx] = eff
        self._class_cache = None

    def maps(self, channels: list[int]) -> NDArray[np.float32]:
        if not channels:
            return np.zeros((0, *self.display_hw), dtype=np.float32)
        up = self._upsample(channels).clamp_(0, 1)
        for i, c in enumerate(channels):
            if c in self.overrides:
                up[i] = self.overrides[c]
        return up.cpu().numpy()

    def effective_class_probs(self) -> torch.Tensor:
        """(K, h, w) class probabilities at model resolution, from the effective (edited) concepts."""
        if not self.overrides:
            return self.class_probs
        if self._class_cache is None:
            concepts = self.concept_probs.float().clone()
            for c, eff in self.overrides.items():
                concepts[c] = F.interpolate(eff[None, None], size=concepts.shape[1:], mode="area")[
                    0, 0
                ]
            with torch.no_grad():
                self._class_cache = torch.softmax(self.classify(concepts[None]).float(), dim=1)[0]
        return self._class_cache

    def class_argmax(self) -> NDArray[np.int64]:
        up = F.interpolate(
            self.effective_class_probs().float()[None],
            size=self.display_hw,
            mode="bilinear",
            align_corners=False,
        )
        return up[0].argmax(0).cpu().numpy()

    def coverage(self, threshold: float) -> NDArray[np.float32]:
        cov = (self.concept_probs >= threshold).float().mean(dim=(1, 2))
        for c, eff in self.overrides.items():
            cov[c] = (eff >= threshold).float().mean()
        return cov.cpu().numpy()

    def pixel_vectors(self, x: int, y: int) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Effective concept and class probabilities at display pixel ``(x, y)``."""
        mx, my = self.model_xy(x, y)
        concept_vec = self.concept_probs[:, my, mx].float()
        for c, eff in self.overrides.items():
            concept_vec[c] = eff[y, x]
        class_vec = self.effective_class_probs()[:, my, mx].float()
        return concept_vec.cpu().numpy(), class_vec.cpu().numpy()

    def model_xy(self, x: int, y: int) -> tuple[int, int]:
        h, w = self.display_hw
        mh, mw = self.concept_probs.shape[1:]
        return min(int(x * mw / w), mw - 1), min(int(y * mh / h), mh - 1)

    def view(self) -> ViewInputs:
        return ViewInputs(rgb=self.rgb, get_maps=self.maps, get_class_argmax=self.class_argmax)


def _resize_display(rgb: NDArray[np.uint8], max_side: int) -> NDArray[np.uint8]:
    h, w = rgb.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale >= 1.0:
        return rgb
    from PIL import Image

    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.BILINEAR))


# --------------------------------------------------------------------------- #
# Front-end: concept tree (a gr.HTML whose DOM is owned by JS and never re-rendered from Python) and a hidden
# carrier that pushes per-image coverage to it.
# --------------------------------------------------------------------------- #
TREE_JS = r"""
const groups = props.tree;
const PRESENT = props.present_min;
const root = element.querySelector('.cx-tree-root');
const selected = new Set();
let coverage = (window.__cxCoverage || {}).coverage || {};
let edited = new Set((window.__cxCoverage || {}).edited || []);
let hideAbsent = true;
let query = '';

root.innerHTML = `
  <div class="cx-tools">
    <input type="search" class="cx-search" placeholder="Search concepts (e.g. acro)">
    <div class="cx-tools-row">
      <label class="cx-opt"><input type="checkbox" class="cx-hide" checked> hide absent</label>
      <button class="cx-btn cx-collapse" type="button">collapse</button>
      <button class="cx-btn cx-clear" type="button">clear selection</button>
    </div>
  </div>
  <div class="cx-sel"></div>
  <div class="cx-groups"></div>`;
const groupsEl = root.querySelector('.cx-groups');
const selEl = root.querySelector('.cx-sel');
const nodes = [];   // {n, l, li, kidsUl, kids: [...], parent}
const byName = {};

function esc(s) { return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])); }

function build(data, parent) {
  const li = document.createElement('li');
  li.className = 'cx-node';
  const hasKids = data.c.length > 0;
  li.innerHTML = `<div class="cx-row">
      <span class="cx-tw">${hasKids ? '▸' : ''}</span>
      <label class="cx-lbl" title="${esc(data.t)}"><input type="checkbox" data-n="${esc(data.n)}">
        <span class="cx-name">${esc(data.l)}</span>${data.r ? `<span class="cx-rank">${esc(data.r)}</span>` : ''}</label>
      <button type="button" class="cx-ins" data-x="${esc(data.x)}" title="Add ${esc(data.x)} to the rule expression">+ rule</button>
      <span class="cx-cov"></span></div>`;
  const node = {n: data.n, l: data.l, r: data.r, li, parent, kids: [], kidsUl: null, open: false};
  nodes.push(node); byName[data.n] = node;
  if (hasKids) {
    const ul = document.createElement('ul');
    ul.className = 'cx-kids'; ul.hidden = true;
    for (const c of data.c) { const k = build(c, node); node.kids.push(k); ul.appendChild(k.li); }
    li.appendChild(ul); node.kidsUl = ul;
    li.querySelector('.cx-tw').addEventListener('click', () => setOpen(node, !node.open));
  }
  return node;
}
function setOpen(node, open) {
  if (!node.kidsUl) return;
  node.open = open; node.kidsUl.hidden = !open;
  node.li.querySelector('.cx-tw').textContent = open ? '▾' : '▸';
}

const groupNodes = {};
for (const g of groups) {
  const det = document.createElement('details');
  det.className = 'cx-group'; det.open = g.id === 'taxonomy';
  det.innerHTML = `<summary>${esc(g.label)} <span class="cx-gcount"></span></summary>`;
  const ul = document.createElement('ul'); ul.className = 'cx-list';
  groupNodes[g.id] = {det, list: g.nodes.map(d => { const n = build(d, null); ul.appendChild(n.li); return n; })};
  det.appendChild(ul); groupsEl.appendChild(det);
}

function cov(n) { return coverage[n] ?? 0; }

function refresh() {
  const q = query.trim().toLowerCase();
  // post-order: compute subtree flags
  function visit(node) {
    let present = cov(node.n) >= PRESENT || selected.has(node.n);
    let match = !q || node.l.toLowerCase().includes(q) || node.n.toLowerCase().includes(q);
    const selfMatch = q && match;
    let kidMatch = false;
    for (const k of node.kids) { const r = visit(k); present = present || r.present; kidMatch = kidMatch || r.match; }
    match = match || kidMatch;
    const visible = (!hideAbsent || present) && match;
    node.li.hidden = !visible;
    const c = cov(node.n);
    const covEl = node.li.querySelector(':scope > .cx-row .cx-cov');
    covEl.textContent = c > 0 ? (c * 100).toFixed(c < 0.01 ? 2 : 1) + '%' : '';
    node.li.classList.toggle('cx-absent', c < PRESENT);
    node.li.classList.toggle('cx-edited', edited.has(node.n));
    node.li.classList.toggle('cx-match', !!selfMatch);
    if (q && kidMatch) setOpen(node, true);
    return {present, match};
  }
  function countPresent(node) {
    return (cov(node.n) >= PRESENT ? 1 : 0) + node.kids.reduce((s, k) => s + countPresent(k), 0);
  }
  for (const g of groups) {
    let anyMatch = false, present = 0;
    for (const n of groupNodes[g.id].list) {
      const r = visit(n); anyMatch = anyMatch || r.match; present += countPresent(n);
    }
    groupNodes[g.id].det.querySelector('.cx-gcount').textContent = `(${present} present)`;
    if (q && anyMatch) groupNodes[g.id].det.open = true;
  }
  renderSelected();
}

function renderSelected() {
  if (!selected.size) { selEl.innerHTML = '<span class="cx-hint">No concepts selected</span>'; return; }
  selEl.innerHTML = [...selected].map(n => {
    const node = byName[n];
    const label = node ? node.l + (node.r ? ` <i>${esc(node.r)}</i>` : '') : esc(n);
    return `<span class="cx-chip" data-n="${esc(n)}">${label} <b>×</b></span>`;
  }).join('');
}

function emit() {
  renderSelected();
  trigger('click', {selected: [...selected]});
}

root.addEventListener('change', e => {
  const t = e.target;
  if (t.classList.contains('cx-hide')) { hideAbsent = t.checked; refresh(); return; }
  if (!t.dataset || !t.dataset.n) return;
  if (t.checked) selected.add(t.dataset.n); else selected.delete(t.dataset.n);
  emit();
});
root.addEventListener('click', e => {
  const b = e.target.closest('.cx-ins'); if (!b) return;
  e.preventDefault();
  trigger('click', {selected: [...selected], insert: b.dataset.x});
});
root.querySelector('.cx-search').addEventListener('input', e => { query = e.target.value; refresh(); });
root.querySelector('.cx-clear').addEventListener('click', () => {
  selected.clear();
  root.querySelectorAll('input[data-n]').forEach(cb => cb.checked = false);
  emit();
});
root.querySelector('.cx-collapse').addEventListener('click', () => nodes.forEach(n => setOpen(n, false)));
selEl.addEventListener('click', e => {
  const chip = e.target.closest('.cx-chip'); if (!chip) return;
  const n = chip.dataset.n; selected.delete(n);
  const cb = root.querySelector(`input[data-n="${CSS.escape(n)}"]`); if (cb) cb.checked = false;
  emit();
});
window.addEventListener('cx-coverage', e => {
  const d = e.detail || {};
  coverage = d.coverage || {}; edited = new Set(d.edited || []);
  if (Array.isArray(d.select)) {
    selected.clear();
    root.querySelectorAll('input[data-n]').forEach(cb => cb.checked = false);
    for (const n of d.select) {
      const node = byName[n]; if (!node) continue;
      selected.add(n);
      const cb = root.querySelector(`input[data-n="${CSS.escape(n)}"]`); if (cb) cb.checked = true;
      for (let a = node.parent; a; a = a.parent) setOpen(a, true);
    }
  }
  refresh();
});
refresh();
"""

TREE_CSS = r"""
.cx-tree-root, .cx-tree-root li, .cx-tree-root label, .cx-tree-root summary { font-size: 13px; }
.cx-tree-root li::marker { content: none; }
.cx-tools { display: flex; flex-direction: column; gap: 4px; margin-bottom: 6px; }
.cx-tools-row { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
.cx-search { width: 100%; padding: 4px 6px; border: 1px solid var(--border-color-primary); border-radius: 6px;
  background: var(--input-background-fill); color: var(--body-text-color); }
.cx-btn { padding: 1px 8px; border: 1px solid var(--border-color-primary); border-radius: 6px; cursor: pointer;
  background: var(--button-secondary-background-fill); color: var(--body-text-color); font-size: 12px; }
.cx-opt { display: flex; gap: 4px; align-items: center; cursor: pointer; }
.cx-sel { display: flex; flex-wrap: wrap; gap: 4px; margin: 4px 0 8px; min-height: 22px; }
.cx-chip { background: var(--color-accent-soft); border-radius: 10px; padding: 1px 8px; cursor: pointer; }
.cx-chip i { opacity: .6; font-size: 11px; }
.cx-hint { opacity: .6; font-style: italic; }
.cx-groups { max-height: 58vh; overflow-y: auto; overscroll-behavior: contain; padding-right: 4px; }
.cx-group { margin-bottom: 4px; }
.cx-group > summary { font-weight: 700; cursor: pointer; padding: 2px 0; }
.cx-list, .cx-kids { list-style: none; margin: 0; padding-left: 14px; }
.cx-list { padding-left: 2px; }
.cx-row { display: flex; align-items: center; gap: 4px; line-height: 1.6; }
.cx-tw { width: 12px; cursor: pointer; user-select: none; opacity: .8; }
.cx-lbl { display: flex; align-items: center; gap: 4px; cursor: pointer; flex: 1; }
.cx-rank { font-size: 10px; opacity: .55; }
.cx-ins { display: none; font-size: 10px; padding: 0 5px; border: 1px solid var(--border-color-primary);
  border-radius: 6px; background: var(--button-secondary-background-fill); color: var(--body-text-color); cursor: pointer; }
.cx-row:hover > .cx-ins { display: inline-block; }
.cx-cov { font-size: 11px; opacity: .8; font-variant-numeric: tabular-nums; }
.cx-absent > .cx-row .cx-name, .cx-absent > .cx-row .cx-cov { opacity: .45; }
.cx-match > .cx-row .cx-name { background: rgba(255, 214, 0, .35); border-radius: 3px; }
.cx-edited > .cx-row .cx-name::after { content: ' ✎'; color: var(--color-accent); font-weight: 700; }
"""

CARRIER_JS = r"""
function push() {
  let data = {};
  try { data = JSON.parse(props.value || '{}'); } catch (e) {}
  window.__cxCoverage = data;
  window.dispatchEvent(new CustomEvent('cx-coverage', {detail: data}));
}
watch('value', push);
push();
"""

APP_CSS = """
.cx-legend { font-size: 13px; display: grid; grid-template-columns: repeat(auto-fill, minmax(240px, 1fr)); column-gap: 16px; }
.cx-caption { grid-column: 1 / -1; font-weight: 600; margin-bottom: 4px; }
.cx-leg-row { display: flex; align-items: center; gap: 6px; line-height: 1.7; }
.cx-sw { width: 18px; height: 18px; border: 1px solid #0006; border-radius: 3px; image-rendering: pixelated; }
.cx-sw[src*="png"] { object-fit: cover; }
.cx-leg-label { flex: 1; }
.cx-legend:has(.cx-sw[style*="120px"]) { grid-template-columns: 1fr; }
.cx-leg-frac, .cx-note { font-size: 12px; opacity: .75; font-variant-numeric: tabular-nums; }
#cx-view img { max-height: 76vh; object-fit: contain; }
#cx-gallery .thumbnail-item img, #cx-gallery .gallery-item img { object-fit: contain !important; }
#cx-edit-bar { align-items: center; }
#cx-mode { align-self: center; }
#cx-mode .wrap { flex-wrap: nowrap; }
#cx-mode label { white-space: nowrap; }
#cx-run, #cx-run button { width: 100%; max-width: 340px; margin: 0 auto; }

/* Pixel panel: MERMAID class, taxonomy ladder (as in the CBM demo Space), concept chips. */
.cx-readout { font-size: 13px; }
.cx-ro-title { font-size: 1.05rem; font-weight: 700; margin-bottom: 4px; }
.cx-ro-section { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .05em;
  color: var(--body-text-color-subdued); margin: 12px 0 4px; }
.cx-hint { color: var(--body-text-color-subdued); font-style: italic; font-size: 12px; margin-bottom: 4px; }
.cx-tx-row { display: flex; align-items: flex-start; gap: 12px; padding: 5px 8px; margin: 0 -8px; border-radius: 8px; }
.cx-tx-rank { flex: 0 0 64px; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: .04em;
  color: var(--body-text-color-subdued); padding-top: 3px; }
.cx-tx-cands { flex: 1; min-width: 0; }
.cx-tx-primary { font-size: 15px; font-weight: 600; line-height: 1.25; word-break: break-word; }
.cx-tx-bar { height: 5px; border-radius: 3px; background: #3b82f6; margin: 5px 0 6px; max-width: 100%; }
.cx-tx-connector { width: 2px; height: 8px; margin-left: 30px; background: rgba(128, 128, 128, .35); }
.cx-alts { display: flex; flex-wrap: wrap; gap: 5px; }
.cx-alt { font-size: 12px; line-height: 1.3; padding: 2px 8px; border-radius: 999px; background: rgba(128, 128, 128, .14); }
.cx-alt small { opacity: .7; }
.cx-chip-on { font-weight: 700; box-shadow: inset 0 0 0 1px rgba(128, 128, 128, .5); }

/* Header (as in the CBM demo Space). */
#cx-header { padding: 0 !important; }
.cx-header-bar { display: flex; align-items: center; gap: 16px; background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary); box-shadow: var(--block-shadow); padding: 14px 20px; border-radius: 10px; }
.cx-header-logo svg { width: 46px; height: 48px; display: block; }
.cx-header-logo svg path { fill: currentColor; }
.cx-header-title { font-size: 1.35rem; font-weight: 700; line-height: 1.25; }
.cx-header-subtitle { margin-top: 2px; color: var(--body-text-color-subdued); font-size: .95rem; }
.cx-header-subtitle b { color: var(--body-text-color); }
"""

# Keyboard shortcuts while editing: a = Add, r = Remove, z = Undo (ignored while typing in a field).
SHORTCUTS_JS = r"""
(() => {
  document.addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const t = e.target;
    if (t && (t.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName))) return;
    const key = e.key.toLowerCase();
    if (key === 'a' || key === 'r') {
      const value = key === 'a' ? 'Add' : 'Remove';
      const input = document.querySelector(`#cx-mode input[value="${value}"]`);
      if (input && !input.checked) input.click();
    } else if (key === 'z') {
      const btn = document.querySelector('#cx-undo');
      if (btn) (btn.tagName === 'BUTTON' ? btn : btn.querySelector('button') || btn).click();
    }
  });
})();
"""

RULES_HELP = """Rules combine concepts per pixel: `*` (and), `+` (or, clamped), `-` (subtract), `max(a, b, ...)`, numbers
and parentheses. Name taxa as `rank:value` (`genus:acropora`) and other concepts by name (`branching`,
`water_surface`). Hover a concept in the tree to see its name, or press its **+ rule** button to append it to the
expression. A rule alone shows its probability map; combined with other concepts it is drawn as an outline."""

# Shown (unchecked) in the Rules tab from the start, so the syntax is visible.
PRESET_RULES: dict[str, str] = {
    "Live hard coral": "order:scleractinia * live",
    "Table Acropora": "tabular * genus:acropora",
    "Algae": "max(algae, macroalgae)",
    "Substrate": "max(sand, rubble, hard_substrate)",
}
# Selected after Run segmentation when nothing is selected yet.
DEFAULT_CONCEPT = "order__scleractinia"

EDIT_HELP = """Select **one** concept, set the threshold, and press **Start editing**: the binarized prediction becomes
the mask. Then click the image: in **Add** mode SAM segments the object under the click and adds it, in **Remove**
mode it cuts it out. Clicking in the other mode *inside the last object* (cyan outline) refines that object instead.
Keys: **a** = Add, **r** = Remove, **z** = Undo. **Save** keeps the mask for this image: it replaces the concept's
prediction everywhere (views, coverage, readout, MERMAID classes) and its pixels are added to all its ancestors.
If the binarized prediction is already right, select the concept and press **Save** without editing. **Download masks**
saves every mask saved for this image (PNGs plus `masks.json`)."""

PLACEHOLDER_NO_IMAGE = "Upload an image or pick a sample, then press Run segmentation."
PLACEHOLDER_NOT_RUN = "Press Run segmentation."
READOUT_EMPTY = "<div class='cx-readout'><div class='cx-ro-title'>Pixel</div><div class='cx-hint'>Click the image to see the predictions at that pixel.</div></div>"


def header_html(logos_dir: Path = _DEMO_DIR / "logos") -> str:
    svg = logos_dir / "mermaid-logo.svg"
    logo = svg.read_text(encoding="utf-8") if svg.is_file() else ""
    return (
        f"<div class='cx-header-bar'><div class='cx-header-logo' aria-hidden='true'>{logo}</div><div>"
        "<div class='cx-header-title'>ReefFormer Concept Demo</div>"
        "<div class='cx-header-subtitle'>Upload an image or pick a sample and press <b>Run segmentation</b>. "
        "Then pick concepts in the tree, combine them with rules, click the image to inspect a pixel, and "
        "correct masks with SAM.</div></div></div>"
    )


def draw_click_marker(rgb: NDArray[np.uint8], xy: tuple[int, int]) -> NDArray[np.uint8]:
    """A white ring with a red dot at ``xy``, sized to the image."""
    h, w = rgb.shape[:2]
    r = max(6, round(min(h, w) * 0.015))
    yy, xx = np.ogrid[:h, :w]
    d2 = (xx - xy[0]) ** 2 + (yy - xy[1]) ** 2
    out = rgb.copy()
    out[(d2 <= (r + 2) ** 2) & (d2 >= (r - 1) ** 2)] = (255, 255, 255)
    out[(d2 < (r - 1) ** 2) & (d2 >= (r - 3) ** 2)] = (20, 20, 20)
    out[d2 <= (r // 3) ** 2] = (230, 40, 40)
    return out


def example_images(static_dir: Path = _DEMO_DIR / "static") -> list[str]:
    """Every image in the sample gallery folder, sorted by name."""
    if not static_dir.is_dir():
        return []
    return sorted(str(p) for p in static_dir.iterdir() if p.suffix.lower() in EXAMPLE_SUFFIXES)


def rule_choices(rules: dict[str, str]) -> list[tuple[str, str]]:
    return [(f"{name}: {expr}" if name != expr else expr, name) for name, expr in rules.items()]


def build_app(
    artifacts: DemoArtifacts,
    catalog: ConceptCatalog,
    model: torch.nn.Module,
    device: torch.device,
    max_side: int,
    sam: SamSegmenter | None,
) -> gr.Blocks:
    input_size = tuple(int(v) for v in artifacts.model_cfg.get("input_size", [512, 512]))
    model_transform, display_transform = build_transforms(input_size)  # type: ignore[arg-type]
    id2label = artifacts.id2label
    atoms = catalog.atom_mapping()
    examples = example_images()
    modes = {"Add": ADD, "Remove": REMOVE}
    for name, expr in PRESET_RULES.items():  # fail at startup, not on the first click
        if not rule_atoms(expr, atoms):
            raise SystemExit(f"Preset rule {name!r} references no concept of this model: {expr}")
        parse(expr)

    def classify(concepts: torch.Tensor) -> torch.Tensor:
        return model.concept_classifier(concepts.to(model.concept_classifier.weight.dtype))

    def tree_payload(
        pred: Prediction | None, threshold: float, select: list[str] | None = None
    ) -> str:
        """Coverage and edited concepts for the tree; ``select`` also replaces its selection."""
        if pred is None:
            return "{}"
        fr = pred.coverage(threshold)
        coverage = {
            name: round(float(fr[i]), 5)
            for name, i in catalog.index.items()
            if name in catalog.nodes
        }
        payload = {"coverage": coverage, "edited": sorted(pred.edits)}
        if select is not None:
            payload["select"] = select
        return json.dumps(payload)

    def single_concept(selection: list[str] | None) -> str | None:
        sel = [s for s in (selection or []) if s in catalog.nodes]
        return sel[0] if len(sel) == 1 else None

    def readout_at(pred: Prediction, xy, selection, threshold: float) -> str:
        x, y = xy
        concept_vec, class_vec = pred.pixel_vectors(x, y)
        taxa = [
            s
            for s in (selection or [])
            if s in catalog.nodes and catalog.group_of(s) == GROUP_TAXONOMY
        ]
        return pixel_readout_html(
            catalog,
            concept_vec,
            class_vec,
            id2label,
            (x, y),
            threshold,
            taxonomy_colors(catalog, taxa),
        )

    def render(
        pred,
        selection,
        rules,
        active_rules,
        threshold,
        binarize,
        opacity,
        show_classes,
        edit,
        mode,
        click_xy,
    ):
        if pred is None:
            return None, legend_html([], PLACEHOLDER_NO_IMAGE), READOUT_EMPTY
        readout_html = (
            readout_at(pred, click_xy, selection, threshold) if click_xy else READOUT_EMPTY
        )
        if edit is not None:
            img, items, caption = compose_edit_view(
                pred.rgb,
                edit,
                threshold=threshold,
                opacity=opacity,
                label=catalog.label_of(edit.concept),
                mode=modes.get(mode, ADD),
            )
            return img, legend_html(items, caption), readout_html
        sel = list(selection or []) + [r for r in (active_rules or []) if r in (rules or {})]
        try:
            img, items, caption = compose_view(
                pred.view(),
                catalog,
                sel,
                rules or {},
                threshold=threshold,
                binarize=binarize,
                opacity=opacity,
                show_classes=show_classes,
                id2label=id2label,
            )
        except ConceptExpressionError as exc:
            gr.Warning(f"Rule error: {exc}")
            return pred.rgb, legend_html([], f"Rule error: {exc}"), readout_html
        edited = [catalog.label_of(n) for n in sorted(pred.edits)]
        if edited:
            caption += f" | edited: {', '.join(edited)}"
        if click_xy:
            img = draw_click_marker(img, click_xy)
        return img, legend_html(items, caption), readout_html

    def clear_prediction(image):
        placeholder = PLACEHOLDER_NOT_RUN if image is not None else PLACEHOLDER_NO_IMAGE
        return (
            None,
            "{}",
            None,
            legend_html([], placeholder),
            READOUT_EMPTY,
            None,
            EDIT_IDLE,
            None,
            gr.update(value=None, interactive=False),
        )

    @torch.no_grad()
    def run_inference(image, image_name: str, threshold: float, selection, active_rules):
        if image is None:
            gr.Warning("Upload an image or pick a sample first.")
            return None, "{}", gr.update(), None, EDIT_IDLE, None, gr.update()
        rgb = np.ascontiguousarray(image[..., :3]).astype(np.uint8)
        tensor, _ = preprocess(rgb, model_transform, display_transform)
        class_probs, concept_probs, _ = predict(model, tensor.to(device))
        pred = Prediction(
            rgb=_resize_display(rgb, max_side),
            concept_probs=torch.from_numpy(concept_probs).to(device=device, dtype=torch.float16),
            class_probs=torch.from_numpy(class_probs).to(device=device, dtype=torch.float16),
            classify=classify,
            image_name=image_name or "image",
        )
        selection = list(selection or [])
        select = None
        if not selection and not active_rules and DEFAULT_CONCEPT in catalog.nodes:
            selection = select = [DEFAULT_CONCEPT]
        payload = tree_payload(pred, threshold, select)
        return pred, payload, selection, None, EDIT_IDLE, None, gr.update()

    def pick_sample(evt: gr.SelectData):
        idx = int(evt.index) if evt.index is not None else 0
        if not 0 <= idx < len(examples):
            return gr.update(), gr.update()
        from PIL import Image

        return np.asarray(Image.open(examples[idx]).convert("RGB")), Path(examples[idx]).stem

    def on_tree(expr: str, evt: gr.EventData):
        insert = getattr(evt, "insert", None)
        selected = list(getattr(evt, "selected", []) or [])
        if not insert:
            return selected, gr.update()
        gr.Info(f"Added {insert} to the rule expression (Rules tab).")
        return selected, f"{(expr or '').rstrip()} {insert}".strip()

    def add_rule(name: str, expr: str, rules: dict, active: list[str]):
        name, expr = (name or "").strip(), (expr or "").strip()
        rules = dict(rules or {})
        if not expr:
            gr.Warning("Enter a rule expression.")
            return rules, gr.update(), name, expr, gr.update()
        name = name or expr
        try:
            if not rule_atoms(expr, atoms):
                raise ConceptExpressionError("A rule must reference at least one concept")
            parse(expr)
        except ConceptExpressionError as exc:
            gr.Warning(f"Rule error: {exc}")
            return rules, gr.update(), name, expr, gr.update()
        rules[name] = expr
        active = [*dict.fromkeys([*(active or []), name])]
        return (
            rules,
            gr.update(choices=rule_choices(rules), value=active),
            "",
            "",
            gr.update(choices=list(rules), value=None),
        )

    def load_rule(name: str | None, rules: dict):
        if not name or name not in (rules or {}):
            return gr.update(), gr.update()
        return name, rules[name]

    def remove_unchecked(rules: dict, active: list[str]):
        keep = set(active or []) | set(PRESET_RULES)
        rules = {k: v for k, v in (rules or {}).items() if k in keep}
        return (
            rules,
            gr.update(choices=rule_choices(rules), value=list(active or [])),
            gr.update(choices=list(rules), value=None),
        )

    def on_view_click(pred, edit, mode, evt: gr.SelectData):
        if pred is None or evt.index is None:
            return edit, gr.update()
        x, y = int(evt.index[0]), int(evt.index[1])
        h, w = pred.display_hw
        x, y = min(max(x, 0), w - 1), min(max(y, 0), h - 1)
        if edit is None:
            return edit, (x, y)
        assert sam is not None and pred.sam_image is not None
        kind = edit.click(x, y, modes.get(mode, ADD), lambda pts: sam.segment(pred.sam_image, pts))
        logger.info("SAM %s click (%d, %d) in %s mode: %s object", edit.concept, x, y, mode, kind)
        return edit, gr.update()

    # -- editing ------------------------------------------------------------ #
    def edit_status(edit: MaskEdit | None, threshold: float) -> str:
        if edit is None:
            return EDIT_IDLE
        frac = float(edit.mask(threshold).mean())
        return (
            f"**Editing {catalog.label_of(edit.concept)}**: mask {frac:.1%} of the image, "
            f"{len(edit.objects)} SAM object(s). Click the image to edit (a = Add, r = Remove, z = Undo); "
            "Save or Cancel when done."
        )

    def masks_download(pred: Prediction | None):
        if pred is None or not pred.edits:
            return gr.update(value=None, interactive=False)
        out = Path(tempfile.mkdtemp(prefix="cx_masks_")) / f"{pred.image_name}_masks.zip"
        write_masks_zip(out, catalog, pred.edits, pred.edit_info, pred.image_name)
        return gr.update(value=str(out), interactive=True)

    def start_edit(pred: Prediction | None, selection: list[str], threshold: float):
        if sam is None:
            gr.Warning("SAM is not loaded (started with --no-sam).")
            return None, EDIT_IDLE
        concept = single_concept(selection)
        if pred is None or concept is None:
            gr.Warning("Run segmentation and select exactly one concept in the tree.")
            return None, EDIT_IDLE
        if pred.sam_image is None:
            pred.sam_image = sam.embed(pred.rgb)
        edit = MaskEdit(concept=concept, base_prob=pred.maps([catalog.index[concept]])[0])
        return edit, edit_status(edit, threshold)

    def undo_edit(edit, threshold):
        if edit is not None:
            edit.undo()
        return edit, edit_status(edit, threshold)

    def reset_edit(edit, threshold):
        if edit is not None:
            edit.reset()
        return edit, edit_status(edit, threshold)

    def store_mask(pred: Prediction, concept: str, mask, info: dict) -> None:
        pred.set_edits(catalog, {**pred.edits, concept: mask})
        pred.edit_info[concept] = info

    def save_edit(pred, edit, threshold):
        if pred is None or edit is None:
            return pred, None, gr.update(), EDIT_IDLE, gr.update()
        sam_objects = len(edit.objects)
        store_mask(
            pred,
            edit.concept,
            edit.mask(threshold),
            {
                "source": "SAM-edited prediction" if sam_objects else "binarized prediction",
                "threshold": threshold,
                "sam_objects": sam_objects,
            },
        )
        gr.Info(f"Saved the mask of {catalog.label_of(edit.concept)}.")
        return pred, None, tree_payload(pred, threshold), EDIT_IDLE, masks_download(pred)

    def save_mask(pred, edit, selection, threshold):
        """Save the edited mask, or, when not editing, the selected concept's binarized prediction as is."""
        if edit is not None:
            return save_edit(pred, edit, threshold)
        concept = single_concept(selection)
        if pred is None or concept is None:
            gr.Warning("Run segmentation and select exactly one concept in the tree.")
            return pred, None, gr.update(), EDIT_IDLE, gr.update()
        mask = pred.maps([catalog.index[concept]])[0] >= threshold
        store_mask(
            pred,
            concept,
            mask,
            {"source": "binarized prediction", "threshold": threshold, "sam_objects": 0},
        )
        gr.Info(
            f"Saved the binarized mask of {catalog.label_of(concept)} ({mask.mean():.1%} of the image)."
        )
        return pred, None, tree_payload(pred, threshold), EDIT_IDLE, masks_download(pred)

    def revert(pred, selection, threshold):
        concept = single_concept(selection)
        if pred is None or concept is None or concept not in pred.edits:
            gr.Warning("Select exactly one saved concept (marked ✎) to revert.")
            return pred, gr.update(), gr.update()
        pred.set_edits(catalog, {k: v for k, v in pred.edits.items() if k != concept})
        pred.edit_info.pop(concept, None)
        return pred, tree_payload(pred, threshold), masks_download(pred)

    with gr.Blocks(title="ReefFormer Concept Demo") as app:
        pred_state = gr.State(None)
        selection = gr.State([])
        rules_state = gr.State(dict(PRESET_RULES))
        edit_state = gr.State(None)
        click_state = gr.State(None)
        image_name = gr.State("")
        gr.HTML(header_html(), elem_id="cx-header")

        with gr.Row(equal_height=True):
            with gr.Column(scale=1, min_width=260):
                image_in = gr.Image(
                    label="Image", type="numpy", height=280, sources=["upload", "clipboard"]
                )
            with gr.Column(scale=2, min_width=320):
                gallery = gr.Gallery(
                    value=[(p, Path(p).stem) for p in examples],
                    label="Sample images",
                    columns=6,
                    height=280,
                    allow_preview=False,
                    elem_id="cx-gallery",
                )
        run_btn = gr.Button("Run segmentation", variant="primary", size="lg", elem_id="cx-run")

        with gr.Row():
            with gr.Column(scale=1, min_width=320):
                with gr.Row():
                    threshold = gr.Slider(
                        0.05, 0.95, value=DEFAULT_THRESHOLD, step=0.05, label="Threshold"
                    )
                    opacity = gr.Slider(0.0, 1.0, value=DEFAULT_OPACITY, step=0.05, label="Opacity")
                with gr.Row():
                    binarize = gr.Checkbox(False, label="Binarize single concept")
                    show_classes = gr.Checkbox(False, label="MERMAID classes")
                with gr.Tabs():
                    with gr.Tab("Concepts"):
                        tree = gr.HTML(
                            value="",
                            html_template='<div class="cx-tree-root"></div>',
                            css_template=TREE_CSS,
                            js_on_load=TREE_JS,
                            elem_id="cx-tree",
                            tree=catalog.tree_payload(),
                            present_min=PRESENT_MIN_FRACTION,
                        )
                    with gr.Tab("Rules"):
                        rules_box = gr.CheckboxGroup(
                            choices=rule_choices(PRESET_RULES),
                            value=[],
                            label="Rules (checked = shown)",
                        )
                        gr.Markdown(RULES_HELP)
                        rule_pick = gr.Dropdown(
                            choices=list(PRESET_RULES),
                            value=None,
                            label="Load a rule into the editor",
                        )
                        rule_expr = gr.Textbox(
                            label="Expression", placeholder="branching * (1 - genus:acropora)"
                        )
                        rule_name = gr.Textbox(
                            label="Name (optional; an existing name is replaced)",
                            placeholder="branching non-acropora",
                        )
                        with gr.Row():
                            add_btn = gr.Button("Add rule", size="sm")
                            prune_btn = gr.Button("Delete unchecked (own) rules", size="sm")
                coverage_carrier = gr.HTML(
                    value="{}", html_template="", js_on_load=CARRIER_JS, visible="hidden"
                )
            with gr.Column(scale=2, min_width=420):
                with gr.Group():
                    with gr.Row(equal_height=True, elem_id="cx-edit-bar"):
                        start_btn = gr.Button(
                            "✎ Start editing", variant="primary", size="sm", min_width=120
                        )
                        edit_mode = gr.Radio(
                            [("Add (a)", "Add"), ("Remove (r)", "Remove")],
                            value="Add",
                            show_label=False,
                            container=False,
                            min_width=250,
                            elem_id="cx-mode",
                        )
                        save_btn = gr.Button("Save", variant="primary", size="sm", min_width=70)
                        cancel_btn = gr.Button("Cancel", size="sm", min_width=70)
                    with gr.Row(equal_height=True):
                        undo_btn = gr.Button("Undo (z)", size="sm", min_width=70, elem_id="cx-undo")
                        reset_btn = gr.Button("Reset", size="sm", min_width=70)
                        revert_btn = gr.Button("Revert to prediction", size="sm", min_width=140)
                        download_btn = gr.DownloadButton(
                            "Download masks", size="sm", min_width=130, interactive=False
                        )
                    edit_md = gr.Markdown(EDIT_IDLE, padding=True)
                with gr.Accordion("How mask editing works", open=False):
                    gr.Markdown(EDIT_HELP)
                view = gr.Image(
                    label="View (click to inspect a pixel, or to edit while editing)",
                    interactive=False,
                    elem_id="cx-view",
                )
                legend = gr.HTML(legend_html([], PLACEHOLDER_NO_IMAGE))
            with gr.Column(scale=1, min_width=280):
                readout = gr.HTML(READOUT_EMPTY)

        render_inputs = [
            pred_state,
            selection,
            rules_state,
            rules_box,
            threshold,
            binarize,
            opacity,
            show_classes,
            edit_state,
            edit_mode,
            click_state,
        ]
        ev = {
            "fn": render,
            "inputs": render_inputs,
            "outputs": [view, legend, readout],
            "trigger_mode": "always_last",
        }

        gallery.select(pick_sample, None, [image_in, image_name])
        image_in.upload(lambda: "upload", None, image_name)
        image_in.change(
            clear_prediction,
            image_in,
            [
                pred_state,
                coverage_carrier,
                view,
                legend,
                readout,
                edit_state,
                edit_md,
                click_state,
                download_btn,
            ],
        )
        run_btn.click(
            run_inference,
            [image_in, image_name, threshold, selection, rules_box],
            [
                pred_state,
                coverage_carrier,
                selection,
                edit_state,
                edit_md,
                click_state,
                download_btn,
            ],
        ).then(**ev)
        tree.click(on_tree, rule_expr, [selection, rule_expr], trigger_mode="always_last").then(
            **ev
        )
        threshold.release(tree_payload, [pred_state, threshold], coverage_carrier).then(
            edit_status, [edit_state, threshold], edit_md
        ).then(**ev)
        opacity.release(**ev)
        binarize.change(**ev)
        show_classes.change(**ev)
        rules_box.change(**ev)
        edit_mode.change(**ev)
        rule_outputs = [rules_state, rules_box, rule_name, rule_expr, rule_pick]
        add_btn.click(add_rule, [rule_name, rule_expr, rules_state, rules_box], rule_outputs)
        rule_expr.submit(add_rule, [rule_name, rule_expr, rules_state, rules_box], rule_outputs)
        rule_pick.select(load_rule, [rule_pick, rules_state], [rule_name, rule_expr])
        prune_btn.click(
            remove_unchecked, [rules_state, rules_box], [rules_state, rules_box, rule_pick]
        )
        view.select(
            on_view_click,
            [pred_state, edit_state, edit_mode],
            [edit_state, click_state],
        ).then(edit_status, [edit_state, threshold], edit_md).then(**ev)
        start_btn.click(start_edit, [pred_state, selection, threshold], [edit_state, edit_md]).then(
            **ev
        )
        undo_btn.click(undo_edit, [edit_state, threshold], [edit_state, edit_md]).then(**ev)
        reset_btn.click(reset_edit, [edit_state, threshold], [edit_state, edit_md]).then(**ev)
        save_outputs = [pred_state, edit_state, coverage_carrier, edit_md, download_btn]
        save_btn.click(
            save_mask, [pred_state, edit_state, selection, threshold], save_outputs
        ).then(**ev)
        cancel_btn.click(lambda: (None, EDIT_IDLE), None, [edit_state, edit_md]).then(**ev)
        revert_btn.click(
            revert,
            [pred_state, selection, threshold],
            [pred_state, coverage_carrier, download_btn],
        ).then(**ev)
    return app


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--checkpoint", default=os.environ.get("DEMO_CHECKPOINT"), help="model checkpoint file"
    )
    p.add_argument(
        "--model-config", default=os.environ.get("DEMO_MODEL_CONFIG"), help="model config YAML"
    )
    p.add_argument(
        "--backbone-config",
        help="folder with the backbone's config.json; skips downloading the gated backbone weights "
        "(the checkpoint must contain them)",
    )
    p.add_argument("--id2label", help="id2label.json (default: next to the checkpoint, else demo/)")
    p.add_argument(
        "--concept-id2name",
        help="concept_id2name.json (default: next to the checkpoint, else demo/)",
    )
    p.add_argument(
        "--taxonomy-csv", default=os.environ.get("DEMO_TAXONOMY_CSV", default_taxonomy_csv())
    )
    p.add_argument("--device", default=None)
    p.add_argument("--display-max-side", type=int, default=DEFAULT_DISPLAY_MAX_SIDE)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    p.add_argument(
        "--sam-model", default=DEFAULT_SAM_MODEL, help="SAM 2 checkpoint (HF id or path)"
    )
    p.add_argument("--no-sam", action="store_true", help="do not load SAM (disables mask editing)")
    return p


def _sibling_or_none(checkpoint: str, filename: str) -> str | None:
    candidate = Path(checkpoint).parent / filename
    return str(candidate) if candidate.exists() else None


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _build_parser().parse_args(argv)
    if not args.checkpoint or not args.model_config:
        raise SystemExit(
            "Provide --checkpoint and --model-config (or DEMO_CHECKPOINT / DEMO_MODEL_CONFIG)."
        )
    artifacts = load_artifacts(
        checkpoint=args.checkpoint,
        model_config=args.model_config,
        id2label=args.id2label or _sibling_or_none(args.checkpoint, "id2label.json"),
        concept_id2name=args.concept_id2name
        or _sibling_or_none(args.checkpoint, "concept_id2name.json"),
    )
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(artifacts, device, args.backbone_config)
    catalog = ConceptCatalog.from_id2name(artifacts.concept_id2name, args.taxonomy_csv)
    if len(catalog.names) != model.concept_classifier.in_channels:
        raise SystemExit(
            f"concept_id2name has {len(catalog.names)} channels but the model has "
            f"{model.concept_classifier.in_channels}; pass the matching --concept-id2name."
        )
    sam = None if args.no_sam else SamSegmenter(args.sam_model, device)
    app = build_app(artifacts, catalog, model, device, args.display_max_side, sam)
    app.queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share, css=APP_CSS, js=SHORTCUTS_JS
    )


if __name__ == "__main__":
    main()
