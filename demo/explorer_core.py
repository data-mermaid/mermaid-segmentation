"""Model-independent logic for the concept explorer demo (``concept_explorer.py``).

Everything here works on numpy arrays so it can be tested without a checkpoint:

* :class:`ConceptCatalog` groups the model's concept channels into a taxonomy tree (built from
  ``class_to_concepts.csv``) and flat morphology / health / auxiliary lists. ``<rank>__none`` channels are hidden.
* :func:`compose_view` renders one view of an image from a selection of concepts:

  - exactly one concept (or rule) selected and MERMAID classes off: a probability heatmap, optionally binarized;
  - otherwise a layered map. Fill layer: the selected taxa, finest rank first (per pixel the argmax over the
    selected genera above the threshold, then the selected families on pixels still empty, ...), then the selected
    auxiliary concepts on pixels still empty, or the MERMAID class argmax when classes are on. On top: one hatch
    primitive per selected morphology concept (a pixel above the threshold for several of them shows the union of
    their primitives, i.e. a combined label), bleached as a white stipple, live as dimming of non-live pixels, and
    rules as coloured outlines.
"""

from __future__ import annotations

import base64
import colorsys
import html
import io
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import colormaps
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage

from mermaidseg.dataset_reconciliation.concepts import (
    HEALTH_CONCEPTS,
    MORPHOLOGIC_CONCEPTS,
    TAXONOMIC_CONCEPTS,
    parse_concept_rank,
)
from mermaidseg.model.concept_expr import ConceptExpressionError, evaluate, tokenize

RANKS: tuple[str, ...] = tuple(TAXONOMIC_CONCEPTS)  # coarsest -> finest
HIDDEN_VALUES = frozenset({"none", "not_given"})

GROUP_TAXONOMY = "taxonomy"
GROUP_MORPHOLOGY = "morphology"
GROUP_HEALTH = "health"
GROUP_AUXILIARY = "auxiliary"
GROUP_LABELS: dict[str, str] = {
    GROUP_TAXONOMY: "Taxonomy",
    GROUP_MORPHOLOGY: "Morphology",
    GROUP_HEALTH: "Health",
    GROUP_AUXILIARY: "Auxiliary",
}

# A channel is "absent" from an image when less than this fraction of pixels is above the threshold.
PRESENT_MIN_FRACTION = 0.001
# Legend entries covering less than this fraction of the image are dropped.
LEGEND_MIN_FRACTION = 0.001
# MERMAID classes with no taxonomy: when one is a pixel's top class, the readout skips the taxonomy ladder.
TAXONOMY_SKIP_CLASS_LABELS = frozenset(
    {
        "background",
        "bare substrate",
        "dark",
        "human",
        "human-made structure",
        "ignore",
        "rock",
        "rubble",
        "sand",
        "transect tools",
    }
)

HEATMAP_CMAP = "inferno"
BINARY_COLOR: tuple[int, int, int] = (255, 214, 0)
LIVE_DIM_FACTOR = 0.4
RULE_COLORS: tuple[tuple[int, int, int], ...] = (
    (255, 0, 200),
    (0, 230, 255),
    (255, 235, 0),
    (120, 255, 0),
    (255, 120, 0),
    (170, 90, 255),
)

# Fixed fill colours for auxiliary concepts; anything not listed gets a neutral fallback.
AUXILIARY_COLORS: dict[str, tuple[int, int, int]] = {
    "sand": (237, 214, 158),
    "rubble": (176, 160, 140),
    "hard_substrate": (128, 128, 128),
    "algae": (86, 168, 72),
    "macroalgae": (34, 110, 40),
    "calcifying": (232, 140, 160),
    "background": (60, 60, 60),
    "dark": (25, 25, 35),
    "water column": (40, 90, 160),
    "water surface": (140, 200, 240),
    "fish": (255, 150, 40),
    "human": (255, 200, 180),
    "anthropogenic": (200, 60, 60),
    "trash": (150, 40, 40),
    "transect": (250, 250, 250),
    "transect_line": (255, 255, 120),
}
AUXILIARY_FALLBACK: tuple[int, int, int] = (200, 200, 200)

# Hatch primitives for morphology concepts. A combination of concepts is drawn as the union of their primitives.
HATCH_PRIMITIVES: tuple[str, ...] = (
    "diag",
    "antidiag",
    "horizontal",
    "vertical",
    "shallow",
    "steep",
    "rings",
    "plus",
)


# --------------------------------------------------------------------------- #
# Concept catalog.
# --------------------------------------------------------------------------- #
@dataclass
class ConceptNode:
    name: str  # channel name, e.g. ``genus__acropora`` or ``branching``
    label: str  # display name
    group: str
    rank: str | None = None
    parent: str | None = None
    children: list[str] = field(default_factory=list)


def _pretty(value: str) -> str:
    return value.replace("_", " ").strip().capitalize()


def _taxonomy_lineages(taxonomy_csv: str | Path | None) -> list[dict[str, str]]:
    if taxonomy_csv is None or not Path(taxonomy_csv).exists():
        return []
    df = pd.read_csv(taxonomy_csv, usecols=lambda c: c in RANKS)
    df = df.astype(str).apply(lambda col: col.str.strip().str.lower())
    return df.drop_duplicates().to_dict("records")


class ConceptCatalog:
    """The model's concept channels, grouped for display."""

    def __init__(
        self, concept_names: Sequence[str], taxonomy_csv: str | Path | None = None
    ) -> None:
        self.names: list[str] = list(concept_names)
        self.index: dict[str, int] = {name: i for i, name in enumerate(self.names)}
        self.nodes: dict[str, ConceptNode] = {}
        self.roots: dict[str, list[str]] = {g: [] for g in GROUP_LABELS}

        morph, health = set(MORPHOLOGIC_CONCEPTS), set(HEALTH_CONCEPTS)
        for name in self.names:
            rank, value = parse_concept_rank(name)
            if rank is not None:
                if value in HIDDEN_VALUES:
                    continue
                self.nodes[name] = ConceptNode(name, _pretty(value), GROUP_TAXONOMY, rank=rank)
                continue
            # NONCORAL_CONCEPTS and any binary concept unknown to concepts.py go to the auxiliary group.
            group = (
                GROUP_MORPHOLOGY
                if name in morph
                else GROUP_HEALTH
                if name in health
                else GROUP_AUXILIARY
            )
            self.nodes[name] = ConceptNode(name, _pretty(name), group)
            self.roots[group].append(name)

        self._link_taxonomy(_taxonomy_lineages(taxonomy_csv))
        for group in (GROUP_MORPHOLOGY, GROUP_HEALTH, GROUP_AUXILIARY):
            self.roots[group].sort(key=lambda n: self.nodes[n].label)

    def _link_taxonomy(self, lineages: list[dict[str, str]]) -> None:
        """Parent of a taxon = its nearest coarser-rank ancestor that is a visible channel."""
        votes: dict[str, Counter[str]] = {}
        for row in lineages:
            path = [
                f"{rank}__{row[rank]}"
                for rank in RANKS
                if row.get(rank) not in HIDDEN_VALUES | {"nan", None}
            ]
            path = [p for p in path if p in self.nodes]
            for parent, child in zip(path[:-1], path[1:], strict=True):
                votes.setdefault(child, Counter())[parent] += 1
        for name, node in self.nodes.items():
            if node.group != GROUP_TAXONOMY:
                continue
            if name in votes:
                node.parent = votes[name].most_common(1)[0][0]
                self.nodes[node.parent].children.append(name)
            else:
                self.roots[GROUP_TAXONOMY].append(name)
        rank_pos = {r: i for i, r in enumerate(RANKS)}
        key = lambda n: (rank_pos.get(self.nodes[n].rank or "", 99), self.nodes[n].label)  # noqa: E731
        self.roots[GROUP_TAXONOMY].sort(key=key)
        for node in self.nodes.values():
            node.children.sort(key=key)

    @classmethod
    def from_id2name(
        cls, concept_id2name: Mapping[int, str], taxonomy_csv: str | Path | None
    ) -> ConceptCatalog:
        return cls([name for _, name in sorted(concept_id2name.items())], taxonomy_csv)

    def group_of(self, name: str) -> str:
        return self.nodes[name].group

    def label_of(self, name: str) -> str:
        node = self.nodes.get(name)
        if node is None:
            return name
        return f"{node.label} ({node.rank})" if node.rank else node.label

    def ancestors(self, name: str) -> list[str]:
        out = []
        parent = self.nodes[name].parent
        while parent is not None:
            out.append(parent)
            parent = self.nodes[parent].parent
        return out

    def rule_name(self, name: str) -> str:
        """How rules refer to a concept: ``rank:value`` for taxa, else the channel name with spaces as underscores."""
        rank, value = parse_concept_rank(name)
        return f"{rank}:{value}" if rank is not None else name.replace(" ", "_")

    def tooltip(self, name: str) -> str:
        """Hover text: rule name, plus the lineage for taxa (e.g. ``Animalia › Cnidaria › ...``)."""
        node = self.nodes[name]
        text = f"In rules: {self.rule_name(name)}"
        if node.rank:
            lineage = [self.nodes[a].label for a in reversed(self.ancestors(name))] + [node.label]
            text += "\n" + " › ".join(lineage)
        return text

    def tree_payload(self) -> list[dict]:
        """JSON-able tree for the front-end: ``[{id, label, nodes: [{n, l, r, t, x, c}]}]`` (``t``: tooltip,
        ``x``: rule name)."""

        def node_json(name: str) -> dict:
            node = self.nodes[name]
            return {
                "n": name,
                "l": node.label,
                "r": node.rank or "",
                "t": self.tooltip(name),
                "x": self.rule_name(name),
                "c": [node_json(c) for c in node.children],
            }

        return [
            {
                "id": group,
                "label": GROUP_LABELS[group],
                "nodes": [node_json(n) for n in self.roots[group]],
            }
            for group in GROUP_LABELS
        ]

    def atom_mapping(self) -> dict[str, int]:
        """Atoms usable in rule expressions: channel names, ``rank:value``, and spaces written as underscores."""
        mapping: dict[str, int] = {}
        for name, idx in self.index.items():
            mapping[name] = idx
            mapping[name.replace(" ", "_")] = idx
            rank, value = parse_concept_rank(name)
            if rank is not None:
                mapping[f"{rank}:{value}"] = idx
        return mapping


# --------------------------------------------------------------------------- #
# Rules.
# --------------------------------------------------------------------------- #
def rule_atoms(expression: str, atom_mapping: Mapping[str, int]) -> list[str]:
    """Concept atoms referenced by ``expression``; raises ConceptExpressionError for unknown atoms."""
    atoms = []
    tokens = tokenize(expression)
    for i, tok in enumerate(tokens):
        is_call = i + 1 < len(tokens) and tokens[i + 1].value == "("
        if tok.kind.name != "IDENT" or is_call:
            continue
        if tok.value not in atom_mapping:
            raise ConceptExpressionError(f"Unknown concept {tok.value!r}")
        atoms.append(tok.value)
    return list(dict.fromkeys(atoms))


def evaluate_rule(
    expression: str,
    atom_mapping: Mapping[str, int],
    get_maps: Callable[[list[int]], NDArray[np.float32]],
) -> NDArray[np.float32]:
    """Evaluate a rule on only the channels it references; ``get_maps(idx)`` returns ``(len(idx), H, W)``."""
    atoms = rule_atoms(expression, atom_mapping)
    channels = list(dict.fromkeys(atom_mapping[a] for a in atoms))
    maps = get_maps(channels)
    local = {a: channels.index(atom_mapping[a]) for a in atoms}
    return evaluate(expression, maps, local)


# --------------------------------------------------------------------------- #
# Colours and patterns.
# --------------------------------------------------------------------------- #
def _hsv(h: float, s: float, v: float) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


_RANK_SV: dict[str, tuple[float, float]] = {
    "genus": (0.85, 1.0),
    "family": (0.7, 0.82),
    "order": (0.6, 0.68),
    "class": (0.5, 0.58),
    "phylum": (0.4, 0.5),
    "kingdom": (0.3, 0.42),
}


def taxonomy_colors(
    catalog: ConceptCatalog, shown: Sequence[str]
) -> dict[str, tuple[int, int, int]]:
    """Colours for the taxa in ``shown``: hue intervals are split recursively along the lineage tree restricted to
    the shown taxa (so relatives share hues and unrelated taxa are far apart); finer ranks are brighter."""
    shown_set = set(shown)
    if not shown_set:
        return {}
    keep = set(shown_set)
    for name in shown_set:
        keep.update(catalog.ancestors(name))

    def kids(name: str | None) -> list[str]:
        pool = catalog.roots[GROUP_TAXONOMY] if name is None else catalog.nodes[name].children
        return [c for c in pool if c in keep]

    def weight(name: str) -> int:
        return (name in shown_set) + sum(weight(c) for c in kids(name))

    colors: dict[str, tuple[int, int, int]] = {}

    def assign(name: str | None, lo: float, hi: float) -> None:
        children = kids(name)
        total = sum(weight(c) for c in children)
        start = lo
        for child in children:
            width = (hi - lo) * weight(child) / max(total, 1)
            s, v = _RANK_SV.get(catalog.nodes[child].rank or "", (0.6, 0.8))
            if child in shown_set:
                colors[child] = _hsv(start + width / 2, s, v)
            assign(child, start, start + width)
            start += width

    assign(None, 0.0, 0.92)  # leave a gap so the first and last hues do not meet
    return colors


# Distinct colours handed out to the MERMAID classes present in a view, largest area first.
DISTINCT_COLORS: tuple[tuple[int, int, int], ...] = (
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
    (0, 128, 128),
    (220, 190, 255),
    (170, 110, 40),
    (255, 250, 200),
    (128, 0, 0),
    (170, 255, 195),
    (128, 128, 0),
    (255, 215, 180),
    (0, 0, 128),
    (255, 255, 255),
)
NEUTRAL_CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "sand": (237, 214, 158),
    "rubble": (176, 160, 140),
    "rock": (130, 130, 130),
    "bare substrate": (150, 150, 150),
    "dark": (25, 25, 35),
    "background": (60, 60, 60),
    "ignore": (0, 0, 0),
}


def class_colors(id2label: Mapping[int, str], order: Sequence[int]) -> NDArray[np.uint8]:
    """Palette for MERMAID classes: substrate-like classes in fixed neutral tones; the other classes in ``order``
    (e.g. by area in the current view) get :data:`DISTINCT_COLORS` in turn, then golden-ratio hues."""
    palette = np.full((max(id2label) + 1, 3), 128, dtype=np.uint8)
    for cid, label in id2label.items():
        if label in NEUTRAL_CLASS_COLORS:
            palette[cid] = NEUTRAL_CLASS_COLORS[label]
    rest = [c for c in order if id2label.get(c) not in NEUTRAL_CLASS_COLORS]
    for i, cid in enumerate(rest):
        palette[cid] = (
            DISTINCT_COLORS[i] if i < len(DISTINCT_COLORS) else _hsv(i * 0.618034, 0.8, 0.9)
        )
    return palette


def hatch_pattern(kind: str, height: int, width: int, spacing: int = 18) -> NDArray[np.int8]:
    """Pattern raster: 1 = light stroke, -1 = dark edge next to it (so strokes read on any background), 0 = none."""
    y, x = np.mgrid[0:height, 0:width]
    out = np.zeros((height, width), dtype=np.int8)
    if kind in {"rings", "plus", "dots"}:
        sp = 9 if kind == "dots" else spacing
        dy, dx = (y % sp) - sp / 2, (x % sp) - sp / 2
        if kind == "rings":
            r = np.hypot(dy, dx)
            out[(r >= 2.5) & (r < 4.0)] = 1
            out[((r >= 1.5) & (r < 2.5)) | ((r >= 4.0) & (r < 5.0))] = -1
        elif kind == "dots":
            r = np.hypot(dy, dx)
            out[r < 1.3] = 1
            out[(r >= 1.3) & (r < 2.2)] = -1
        else:
            core = ((np.abs(dy) < 1) & (np.abs(dx) < 4)) | ((np.abs(dx) < 1) & (np.abs(dy) < 4))
            edge = ((np.abs(dy) < 2) & (np.abs(dx) < 5)) | ((np.abs(dx) < 2) & (np.abs(dy) < 5))
            out[edge] = -1
            out[core] = 1
        return out
    phase = {
        "diag": x + y,
        "antidiag": x - y,
        "horizontal": y * 1,
        "vertical": x * 1,
        "shallow": x + 2 * y,
        "steep": 2 * x - y,
    }[kind]
    sp = spacing if kind in {"horizontal", "vertical"} else int(spacing * 1.4)
    d = phase % sp
    out[d == 1] = -1
    out[d < 1] = 1
    return out


def _paint_pattern(
    img: NDArray[np.float32], mask: NDArray[np.bool_], pattern: NDArray[np.int8]
) -> None:
    img[mask & (pattern == -1)] = (0, 0, 0)
    img[mask & (pattern == 1)] = (255, 255, 255)


def _png_data_uri(rgb: NDArray[np.uint8]) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _swatch(color: tuple[int, int, int] | None = None, patterns: Sequence[str] = ()) -> str:
    """Legend swatch: a colour, or hatch primitives (by name) over gray, at 2x so the strokes stay visible."""
    size = 18
    img = np.full((size * 2, size * 2, 3), 110 if color is None else color, dtype=np.float32)
    full = np.ones((size * 2, size * 2), dtype=bool)
    for kind in patterns:
        _paint_pattern(img, full, hatch_pattern(kind, size * 2, size * 2))
    return _png_data_uri(img.astype(np.uint8))


# --------------------------------------------------------------------------- #
# View composition.
# --------------------------------------------------------------------------- #
@dataclass
class ViewInputs:
    """What :func:`compose_view` needs from a prediction, at display resolution."""

    rgb: NDArray[np.uint8]  # (H, W, 3)
    get_maps: Callable[
        [list[int]], NDArray[np.float32]
    ]  # channel indices -> (k, H, W) probabilities
    get_class_argmax: Callable[[], NDArray[np.int64]]  # -> (H, W) MERMAID class ids


@dataclass
class LegendItem:
    label: str
    swatch: str  # data URI
    fraction: float | None = None
    note: str = ""
    swatch_width: int = 18


def _blend(
    base: NDArray[np.float32], color: NDArray[np.float32], alpha: float | NDArray[np.float32]
) -> None:
    base *= 1.0 - alpha
    base += color * alpha


def _outline(mask: NDArray[np.bool_], width: int = 2) -> NDArray[np.bool_]:
    return mask & ~ndimage.binary_erosion(mask, iterations=width, border_value=1)


def compose_view(
    view: ViewInputs,
    catalog: ConceptCatalog,
    selection: Sequence[str],
    rules: Mapping[str, str],
    *,
    threshold: float,
    binarize: bool,
    opacity: float,
    show_classes: bool,
    id2label: Mapping[int, str],
) -> tuple[NDArray[np.uint8], list[LegendItem], str]:
    """Render one view. ``selection`` holds channel names and rule names (keys of ``rules``).

    Returns the image, legend items, and a one-line description of the mode.
    """
    selection = [s for s in dict.fromkeys(selection) if s in catalog.nodes or s in rules]
    rgb = view.rgb.astype(np.float32)
    atoms = catalog.atom_mapping()

    def rule_map(name: str) -> NDArray[np.float32]:
        return evaluate_rule(rules[name], atoms, view.get_maps)

    if not selection and not show_classes:
        return (
            view.rgb,
            [],
            "Nothing selected: select concepts in the tree, or turn on MERMAID classes.",
        )

    if len(selection) == 1 and not show_classes:
        name = selection[0]
        is_rule = name in rules
        prob = rule_map(name) if is_rule else view.get_maps([catalog.index[name]])[0]
        label = f"rule {name}" if is_rule else catalog.label_of(name)
        if binarize:
            mask = prob >= threshold
            _blend(
                rgb,
                np.array(BINARY_COLOR, np.float32),
                opacity * mask[..., None].astype(np.float32),
            )
            items = [
                LegendItem(f"{label} ≥ {threshold:.2f}", _swatch(BINARY_COLOR), float(mask.mean()))
            ]
            return rgb.astype(np.uint8), items, f"Binarized: {label}"
        heat = colormaps[HEATMAP_CMAP](prob)[..., :3].astype(np.float32) * 255.0
        _blend(rgb, heat, opacity)
        frac = float((prob >= threshold).mean())
        bar = (
            colormaps[HEATMAP_CMAP](np.linspace(0, 1, 160))[None, :, :3].repeat(14, 0) * 255
        ).astype(np.uint8)
        items = [
            LegendItem(
                f"P({label}): 0 → 1",
                _png_data_uri(bar),
                frac,
                note=f"area ≥ {threshold:.2f}:",
                swatch_width=120,
            )
        ]
        return rgb.astype(np.uint8), items, f"Probability map: {label}"

    legend: list[LegendItem] = []
    by_group: dict[str, list[str]] = {g: [] for g in GROUP_LABELS}
    rule_names = []
    for name in selection:
        if name in rules:
            rule_names.append(name)
        else:
            by_group[catalog.group_of(name)].append(name)
    h, w = rgb.shape[:2]
    n_pix = float(h * w)

    # Fill layer ----------------------------------------------------------- #
    if show_classes:
        class_ids = view.get_class_argmax()
        counts = np.bincount(class_ids.ravel(), minlength=max(id2label) + 1)
        palette = class_colors(id2label, [int(c) for c in np.argsort(-counts) if counts[c] > 0])
        _blend(rgb, palette[class_ids].astype(np.float32), opacity)
        for cid in np.argsort(-counts):
            frac = counts[cid] / n_pix
            if frac < LEGEND_MIN_FRACTION:
                break
            legend.append(
                LegendItem(
                    id2label.get(int(cid), str(cid)), _swatch(tuple(palette[cid])), float(frac)
                )
            )
    else:
        fill_names: list[str] = []
        fill = np.full((h, w), -1, dtype=np.int32)
        rank_pos = {r: i for i, r in enumerate(RANKS)}
        tax = sorted(by_group[GROUP_TAXONOMY], key=lambda n: -rank_pos[catalog.nodes[n].rank])
        levels = [[n for n in tax if catalog.nodes[n].rank == r] for r in reversed(RANKS)]
        levels = [lvl for lvl in levels if lvl] + (
            [by_group[GROUP_AUXILIARY]] if by_group[GROUP_AUXILIARY] else []
        )
        for level in levels:
            maps = view.get_maps([catalog.index[n] for n in level])
            best = maps.argmax(axis=0)
            assign = (fill < 0) & (maps.max(axis=0) >= threshold)
            fill[assign] = best[assign] + len(fill_names)
            fill_names.extend(level)
        tax_colors = taxonomy_colors(catalog, by_group[GROUP_TAXONOMY])
        lut = np.array(
            [tax_colors.get(n) or AUXILIARY_COLORS.get(n, AUXILIARY_FALLBACK) for n in fill_names]
            or [(0, 0, 0)],
            dtype=np.float32,
        )
        painted = fill >= 0
        if painted.any():
            _blend(rgb, lut[np.maximum(fill, 0)], opacity * painted[..., None].astype(np.float32))
        counts = np.bincount(fill[painted].ravel(), minlength=len(fill_names))
        for i, name in enumerate(fill_names):
            frac = counts[i] / n_pix
            if frac >= LEGEND_MIN_FRACTION:
                legend.append(
                    LegendItem(
                        catalog.label_of(name), _swatch(tuple(int(c) for c in lut[i])), float(frac)
                    )
                )

    # Health -------------------------------------------------------------- #
    health = by_group[GROUP_HEALTH]
    if "live" in health:
        live = view.get_maps([catalog.index["live"]])[0] >= threshold
        rgb[~live] *= LIVE_DIM_FACTOR
        legend.append(
            LegendItem("live (other pixels dimmed)", _swatch((90, 90, 90)), float(live.mean()))
        )

    # Morphology hatches (combinations = union of primitives) ---------------- #
    morph = by_group[GROUP_MORPHOLOGY]
    if morph:
        maps = view.get_maps([catalog.index[n] for n in morph]) >= threshold
        kinds = [HATCH_PRIMITIVES[i % len(HATCH_PRIMITIVES)] for i in range(len(morph))]
        patterns = [hatch_pattern(kind, h, w) for kind in kinds]
        code = np.zeros((h, w), dtype=np.int64)
        for i in range(len(morph)):
            code |= maps[i].astype(np.int64) << i
        combo_counts = Counter(code[code > 0].ravel().tolist())
        for i in range(len(morph)):
            _paint_pattern(rgb, maps[i], patterns[i])
        for combo, count in combo_counts.most_common():
            if count / n_pix < LEGEND_MIN_FRACTION:
                break
            members = [i for i in range(len(morph)) if combo >> i & 1]
            label = " + ".join(catalog.label_of(morph[i]) for i in members)
            legend.append(
                LegendItem(label, _swatch(None, [kinds[i] for i in members]), count / n_pix)
            )

    if "bleached" in health:
        bleached = view.get_maps([catalog.index["bleached"]])[0] >= threshold
        dots = hatch_pattern("dots", h, w)
        _paint_pattern(rgb, bleached, dots)
        legend.append(LegendItem("bleached", _swatch(None, ["dots"]), float(bleached.mean())))

    # Rules as outlines ---------------------------------------------------- #
    for i, name in enumerate(rule_names):
        color = RULE_COLORS[i % len(RULE_COLORS)]
        mask = rule_map(name) >= threshold
        rgb[_outline(mask)] = color
        legend.append(LegendItem(f"rule {name}: {rules[name]}", _swatch(color), float(mask.mean())))

    parts = []
    if show_classes:
        parts.append("MERMAID classes")
    elif by_group[GROUP_TAXONOMY] or by_group[GROUP_AUXILIARY]:
        parts.append("taxonomy/auxiliary fill (finest rank first)")
    if morph:
        parts.append("morphology hatches")
    if health:
        parts.append("health")
    if rule_names:
        parts.append("rule outlines")
    return np.clip(rgb, 0, 255).astype(np.uint8), legend, "Layers: " + ", ".join(parts)


def legend_html(items: Sequence[LegendItem], caption: str) -> str:
    rows = []
    for it in items:
        frac = "" if it.fraction is None else f"{it.fraction:.1%}"
        note = f" <span class='cx-note'>{html.escape(it.note)}</span>" if it.note else ""
        rows.append(
            f"<div class='cx-leg-row'><img src='{it.swatch}' class='cx-sw' style='width:{it.swatch_width}px'/>"
            f"<span class='cx-leg-label'>{html.escape(it.label)}</span>{note}"
            f"<span class='cx-leg-frac'>{frac}</span></div>"
        )
    return f"<div class='cx-legend'><div class='cx-caption'>{html.escape(caption)}</div>{''.join(rows)}</div>"


# --------------------------------------------------------------------------- #
# Coverage and pixel readout.
# --------------------------------------------------------------------------- #
def coverage_fractions(concept_probs: NDArray[np.float32], threshold: float) -> NDArray[np.float32]:
    """Fraction of pixels at or above ``threshold``, per channel of ``(C, H, W)``."""
    return (concept_probs >= threshold).mean(axis=(1, 2)).astype(np.float32)


def _bar_row(
    rank_html: str,
    primary: str,
    p: float,
    alts: Sequence[tuple[str, float]],
    color: tuple[int, int, int] | None,
) -> str:
    """One ladder row: a label column, the top candidate with a confidence bar, and the runners-up as chips."""
    p = float(np.clip(p, 0.0, 1.0))
    style, bar_bg = "", ""
    if color is not None:
        r, g, b = color
        style = f" style='background:rgba({r},{g},{b},.14);box-shadow:inset 0 0 0 1px rgba({r},{g},{b},.5)'"
        bar_bg = f"background:rgb({r},{g},{b});"
    chips = "".join(
        f"<span class='cx-alt' style='opacity:{0.45 + 0.55 * float(np.clip(q, 0, 1)):.2f}'>"
        f"{html.escape(n)} <small>{q:.2f}</small></span>"
        for n, q in alts
    )
    return (
        f"<div class='cx-tx-row{' cx-tx-active' if color else ''}'{style}>"
        f"<div class='cx-tx-rank'>{rank_html}</div><div class='cx-tx-cands'>"
        f"<div class='cx-tx-primary'>{html.escape(primary)} <small>({p:.2f})</small></div>"
        f"<div class='cx-tx-bar' style='width:{p * 100:.0f}%;{bar_bg}'></div>"
        f"{f'<div class=cx-alts>{chips}</div>' if chips else ''}</div></div>"
    )


def pixel_readout_html(
    catalog: ConceptCatalog,
    concept_vec: NDArray[np.float32],
    class_vec: NDArray[np.float32],
    id2label: Mapping[int, str],
    xy: tuple[int, int],
    threshold: float,
    highlight: Mapping[str, tuple[int, int, int]] | None = None,
    top_k: int = 3,
) -> str:
    """Per-pixel panel: top MERMAID classes, a taxonomy ladder (top taxon per rank, kingdom to genus, with its
    confidence bar and the runners-up as chips), and the growth form / health / auxiliary concepts.

    Taxa in ``highlight`` (the selected taxa and their view colours) get a row tinted with that colour.
    """
    highlight = highlight or {}
    parts = [f"<div class='cx-ro-title'>Pixel ({xy[0]}, {xy[1]})</div>"]

    order = np.argsort(-class_vec)[:top_k]
    labels = [id2label.get(int(c), str(c)) for c in order]
    parts.append("<div class='cx-ro-section'>MERMAID class</div>")
    parts.append(
        _bar_row(
            "class",
            labels[0],
            float(class_vec[order[0]]),
            [(lab, float(class_vec[c])) for lab, c in zip(labels[1:], order[1:], strict=True)],
            None,
        )
    )

    parts.append("<div class='cx-ro-section'>Taxonomy</div>")
    rows: list[str] = []
    skip = labels[0].strip().lower() in TAXONOMY_SKIP_CLASS_LABELS
    if skip:
        parts.append(f"<div class='cx-hint'>No taxonomy for <b>{html.escape(labels[0])}</b>.</div>")
    else:
        parts.append(
            "<div class='cx-hint'>Bar length = confidence of the top taxon at each rank; the chips are the "
            "runners-up.</div>"
        )
    for rank in () if skip else RANKS:
        cands = [n for n, node in catalog.nodes.items() if node.rank == rank]
        if not cands:
            continue
        cands.sort(key=lambda n: -concept_vec[catalog.index[n]])
        top = cands[:top_k]
        rows.append(
            _bar_row(
                html.escape(rank),
                catalog.nodes[top[0]].label,
                float(concept_vec[catalog.index[top[0]]]),
                [(catalog.nodes[n].label, float(concept_vec[catalog.index[n]])) for n in top[1:]],
                highlight.get(top[0]),
            )
        )
    parts.append("<div class='cx-tx-connector'></div>".join(rows))

    def chip(name: str) -> str:
        p = float(concept_vec[catalog.index[name]])
        on = " cx-chip-on" if p >= threshold else ""
        return f"<span class='cx-alt{on}'>{html.escape(catalog.nodes[name].label)} <small>{p:.2f}</small></span>"

    for group in (GROUP_MORPHOLOGY, GROUP_HEALTH, GROUP_AUXILIARY):
        names = sorted(catalog.roots[group], key=lambda n: -concept_vec[catalog.index[n]])
        if group != GROUP_HEALTH:
            names = [n for n in names if concept_vec[catalog.index[n]] >= 0.2][:5] or names[:1]
        parts.append(
            f"<div class='cx-ro-section'>{GROUP_LABELS[group]}</div>"
            f"<div class='cx-alts'>{''.join(chip(n) for n in names)}</div>"
        )
    parts.append(
        f"<div class='cx-hint'>Bold chips are at or above the threshold ({threshold:.2f}).</div>"
    )
    return "<div class='cx-readout'>" + "".join(parts) + "</div>"


# --------------------------------------------------------------------------- #
# SAM mask editing.
# --------------------------------------------------------------------------- #
ADD, REMOVE = "add", "remove"
Point = tuple[int, int, int]  # (x, y, label): label 1 = part of the object, 0 = not part of it
SegmentFn = Callable[[list[Point]], NDArray[np.bool_]]  # SAM: prompt points -> (H, W) object mask

EDIT_FILL: tuple[int, int, int] = (255, 214, 0)
EDIT_LAST_OBJECT: tuple[int, int, int] = (0, 230, 255)
POINT_IN: tuple[int, int, int] = (40, 220, 60)
POINT_OUT: tuple[int, int, int] = (235, 40, 40)


@dataclass
class SamObject:
    op: str  # ADD or REMOVE
    points: list[Point]
    mask: NDArray[np.bool_]


@dataclass
class MaskEdit:
    """An edit of one concept's binarized mask with SAM.

    The mask is ``prob >= threshold`` (``base_prob`` is the concept's current map, so a re-edit starts from the
    saved mask) with the SAM objects applied in order: ``add`` objects are OR-ed in, ``remove`` objects cut out.
    A click in the opposite mode inside the last object refines that object with a negative point (Add mode inside
    a removed object puts that part back, Remove mode inside an added object trims it); any other click segments
    a new object at the click.
    """

    concept: str
    base_prob: NDArray[np.float32]
    objects: list[SamObject] = field(default_factory=list)
    history: list[list[SamObject]] = field(default_factory=list)

    def mask(self, threshold: float) -> NDArray[np.bool_]:
        out = self.base_prob >= threshold
        for obj in self.objects:
            if obj.op == ADD:
                out |= obj.mask
            else:
                out &= ~obj.mask
        return out

    def click(self, x: int, y: int, mode: str, segment: SegmentFn) -> str:
        """Apply one click; returns ``"refine"`` or ``"new"``."""
        if mode not in (ADD, REMOVE):
            raise ValueError(f"mode must be {ADD!r} or {REMOVE!r}, got {mode!r}")
        self.history.append(list(self.objects))
        last = self.objects[-1] if self.objects else None
        if last is not None and last.op != mode and last.mask[y, x]:
            points = [*last.points, (x, y, 0)]
            self.objects = [*self.objects[:-1], SamObject(last.op, points, segment(points))]
            return "refine"
        points = [(x, y, 1)]
        self.objects = [*self.objects, SamObject(mode, points, segment(points))]
        return "new"

    def undo(self) -> bool:
        if not self.history:
            return False
        self.objects = self.history.pop()
        return True

    def reset(self) -> None:
        if self.objects:
            self.history.append(list(self.objects))
        self.objects = []


def ancestor_lifts(
    catalog: ConceptCatalog, edits: Mapping[str, NDArray[np.bool_]]
) -> dict[str, NDArray[np.bool_]]:
    """For every ancestor of an edited concept, the union of its edited descendants' masks.

    An ancestor's effective map is ``max(its map, lift)``: pixels added to a child are added to all its ancestors.
    """
    lifts: dict[str, NDArray[np.bool_]] = {}
    for name, mask in edits.items():
        if name not in catalog.nodes:
            continue
        for anc in catalog.ancestors(name):
            lifts[anc] = lifts[anc] | mask if anc in lifts else mask.copy()
    return lifts


def _draw_disc(
    img: NDArray[np.float32], x: int, y: int, color: tuple[int, int, int], r: int
) -> None:
    h, w = img.shape[:2]
    y0, y1, x0, x1 = max(0, y - r - 2), min(h, y + r + 3), max(0, x - r - 2), min(w, x + r + 3)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(yy - y, xx - x)
    patch = img[y0:y1, x0:x1]
    patch[d <= r + 2] = (255, 255, 255)
    patch[d <= r] = color


def compose_edit_view(
    rgb: NDArray[np.uint8],
    edit: MaskEdit,
    *,
    threshold: float,
    opacity: float,
    label: str,
    mode: str,
) -> tuple[NDArray[np.uint8], list[LegendItem], str]:
    """The edit view: the current mask as a fill with its outline, the last SAM object outlined, and the clicks
    (green = should be in the mask, red = should not)."""
    mask = edit.mask(threshold)
    img = rgb.astype(np.float32)
    _blend(img, np.array(EDIT_FILL, np.float32), opacity * mask[..., None].astype(np.float32))
    img[_outline(mask, 1)] = (0, 0, 0)
    if edit.objects:
        img[_outline(edit.objects[-1].mask, 2)] = EDIT_LAST_OBJECT
    r = max(4, round(max(rgb.shape[:2]) / 160))
    for obj in edit.objects:
        for x, y, lbl in obj.points:
            in_mask = (lbl == 1) == (obj.op == ADD)
            _draw_disc(img, x, y, POINT_IN if in_mask else POINT_OUT, r)
    base = float((edit.base_prob >= threshold).mean())
    items = [
        LegendItem(
            f"{label}: edited mask",
            _swatch(EDIT_FILL),
            float(mask.mean()),
            note=f"(prediction {base:.1%} →)",
        ),
        LegendItem("last SAM object (other mode inside = refine)", _swatch(EDIT_LAST_OBJECT)),
        LegendItem("click: should be in the mask", _swatch(POINT_IN)),
        LegendItem("click: should not be in the mask", _swatch(POINT_OUT)),
    ]
    caption = f"Editing {label}: {'Add' if mode == ADD else 'Remove'} mode, {len(edit.objects)} SAM object(s)"
    return np.clip(img, 0, 255).astype(np.uint8), items, caption


# --------------------------------------------------------------------------- #
# Export.
# --------------------------------------------------------------------------- #
def _safe_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def write_masks_zip(
    path: str | Path,
    catalog: ConceptCatalog,
    edits: Mapping[str, NDArray[np.bool_]],
    info: Mapping[str, Mapping[str, object]],
    image_name: str = "",
) -> Path:
    """Write the saved masks of one image as ``<concept>.png`` (0/255, display resolution) plus ``masks.json``
    (per concept: label, rank, rule name, coverage, and how it was made, from ``info``)."""
    import json
    import zipfile

    path = Path(path)
    meta: dict[str, object] = {"image": image_name, "masks": {}}
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, mask in edits.items():
            buf = io.BytesIO()
            Image.fromarray(mask.astype(np.uint8) * 255).save(buf, format="PNG")
            filename = f"{_safe_filename(name)}.png"
            zf.writestr(filename, buf.getvalue())
            node = catalog.nodes[name]
            meta["masks"][name] = {  # type: ignore[index]
                "file": filename,
                "label": node.label,
                "rank": node.rank,
                "rule_name": catalog.rule_name(name),
                "height": int(mask.shape[0]),
                "width": int(mask.shape[1]),
                "coverage": round(float(mask.mean()), 5),
                **dict(info.get(name, {})),
            }
        zf.writestr("masks.json", json.dumps(meta, indent=2))
    return path
