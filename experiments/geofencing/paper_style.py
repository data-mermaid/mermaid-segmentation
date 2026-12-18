"""Paper figure style and data for the geofencing figures (``Paper_Figures.ipynb``).

Style as in ``experiments/coral_cover/paper_style.py`` and ``experiments/genus_diversity/paper_style.py``. Data and
scope as in the genus diversity figures: ``cbm_final_resmixed`` step 50k at 768 px, **live hard coral only**, only the
genera the model has a channel for, the same genus-eligible sources (flagged sources with > 5% unmapped
coral labels left out, as in coral cover), and the **plain argmax** (no
"uncertain" rule). The only difference between "base" and "gated" is the gate (``outputs/gate_allow.json`` from
``build_gate.py``): in a source's MEOW realm, the genera with no iNat record and no training annotation there get
probability 0, and the argmax is taken over the rest.
"""

import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
REPO = HERE.parents[1]
CSV = REPO / "configs/class_to_concepts.csv"
CONCEPTS = Path("/data/vision/beery/scratch/sauder/mermaid-segmentation/nbs/model_checkpoints/"
                "cbm_final_resmixed/concept_id2name.json")
GATE = OUT / "gate_allow.json"
REGIONS_CSV = REPO / "experiments/coral_cover/outputs/source_regions.csv"
RUNS = ["pred_final_resmixed_step50000", "pred_final_resmixed_step50000_extra"]  # 18 + 6 extra sources

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,  # cmr10 has no minus glyph; mathtext draws tick-label minus signs
})

COLORS = {"All test data": "#003d3c", "Tropical Atlantic": "#849946", "Western Indo-Pacific": "#99465b",
          "Central Indo-Pacific": "#469984", "Eastern Indo-Pacific": "#5b4699", "Temperate Australasia": "#334267"}
REGION_ORDER = list(COLORS)[1:]
OTHER = "darkgray"
GUIDE = dict(color="#9db7c9", ls=(0, (1, 2)), lw=0.9, zorder=0)
MIN_LIVE_POINTS, MIN_RESOLVED, MIN_TAXA_50 = 500, 0.80, 3  # genus-eligible, as in genus_diversity
TAU = 0.01
MISSING = {"", "not_given", "none", "nan"}


def size_by_images(n, n_min, n_max):
    """Marker area (pt²) on a log scale of the number of images: 30 at n_min, 150 at n_max."""
    return 30 + 120 * (np.log(n) - np.log(n_min)) / (np.log(max(n_max, n_min + 1)) - np.log(n_min))


def place_labels(ax, items, fontsize=8, pad_pt=4, iters=400, **text_kw):
    """Label points without overlaps (as in ``genus_diversity/paper_style.py``). items: (text, x, y, colour)."""
    if not items:
        return
    fig = ax.figure
    fig.canvas.draw()
    to_px, to_data = ax.transData, ax.transData.inverted()
    px_per_pt = fig.dpi / 72
    pts = np.array([to_px.transform((x, y)) for _, x, y, _ in items])
    w = np.array([len(t) * fontsize * 0.48 * px_per_pt for t, *_ in items])
    h = fontsize * 1.2 * px_per_pt
    right = ax.get_window_extent().x1
    flip = pts[:, 0] + pad_pt * px_per_pt + w > right
    lx = np.where(flip, pts[:, 0] - pad_pt * px_per_pt - w, pts[:, 0] + pad_pt * px_per_pt)
    ly = pts[:, 1].copy()
    for _ in range(iters):
        moved = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                if lx[i] < lx[j] + w[j] and lx[j] < lx[i] + w[i] and abs(ly[i] - ly[j]) < h:
                    d = (h - abs(ly[i] - ly[j])) / 2 + 0.5
                    s = 1 if (ly[i], i) >= (ly[j], j) else -1
                    ly[i] += s * d
                    ly[j] -= s * d
                    moved = True
        if not moved:
            break
    for (text, x, y, color), X, Y, P in zip(items, lx, ly, pts):
        moved = abs(Y - P[1]) > 0.4 * h
        ax.annotate(text, (x, y), xytext=to_data.transform((X, Y)), textcoords="data", ha="left", va="center",
                    fontsize=fontsize, color=color, zorder=5,
                    arrowprops=dict(arrowstyle="-", lw=0.7, color=color, alpha=0.9, shrinkA=0, shrinkB=4)
                    if moved else None, **text_kw)


def load():
    """Evaluation data for the eligible sources.

    Returns a dict:
    - ``pts``: annotated live coral points with a channel genus: ``source_id``, ``image_id``, ``region``, ``truth``,
      ``base`` and ``gated`` (predicted genus, "" when not predicted live coral or not a channel genus);
    - ``dense``: per image, variant (``base`` / ``gated``) and channel genus: share of pixels (plain argmax);
    - ``img``: per image (``source_id``, ``image_id``); ``src``: per source (region, images, flagged, ...);
    - ``genera``: the channel genera; ``gate``: per realm, the channel genera the gate removes.
    """
    csv = pd.read_csv(CSV, dtype=str)
    scler = csv[csv["order"].str.lower() == "scleractinia"]
    all_genera = set(scler.genus.dropna().str.lower()) - MISSING
    names_model = set(json.loads(CONCEPTS.read_text()).values())
    genera = sorted(g for g in all_genera if f"genus__{g}" in names_model)
    gate = json.loads(GATE.read_text())
    gpos = {g: i for i, g in enumerate(gate["genera"])}

    runs = [OUT / r for r in RUNS if (OUT / r / "points.parquet").exists()]
    names = json.loads((runs[0] / "genus_names.json").read_text())
    assert all(json.loads((r / "genus_names.json").read_text()) == names for r in runs)
    names = np.array(names)
    pts = pd.concat([pd.read_parquet(r / "points.parquet") for r in runs], ignore_index=True)
    probs = np.concatenate([np.load(r / "genus_probs.npy") for r in runs])
    dense = pd.concat([pd.read_parquet(r / "dense.parquet") for r in runs], ignore_index=True)
    img = pd.concat([pd.read_parquet(r / "dense_images.parquet", columns=["source_id", "image_id"]) for r in runs],
                    ignore_index=True)

    # eligibility (all annotated genera, as in genus_diversity), regions, flags
    regions = pd.read_csv(REGIONS_CSV).set_index("source_id").realm
    spec = importlib.util.spec_from_file_location("coral_cover_paper_style",
                                                  REPO / "experiments/coral_cover/paper_style.py")
    cc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cc)
    flagged = cc.flagged_sources()
    pts["gt_genus"] = pts.gt_genus.astype(str).str.lower()
    live = pts[pts.gt_live]
    rows = []
    for s, d in live.groupby("source_id"):
        vc = d.gt_genus[d.gt_genus.isin(all_genera)].value_counts()
        rows.append({"source_id": s, "region": regions.get(s), "images": int((img.source_id == s).sum()),
                     "live points": len(d), "genus resolved": vc.sum() / len(d),
                     "channel share": vc[vc.index.isin(genera)].sum() / max(vc.sum(), 1),
                     "genus_ok": bool(len(d) >= MIN_LIVE_POINTS and vc.sum() / len(d) >= MIN_RESOLVED
                                      and (vc >= 50).sum() >= MIN_TAXA_50)})
    src = pd.DataFrame(rows).set_index("source_id")
    src["flagged"] = src.index.isin(list(flagged))
    src["gate realm"] = [gate["source_realm"].get(str(s)) for s in src.index]
    src = src[src.genus_ok & src.region.isin(REGION_ORDER) & ~src.flagged]
    assert (src["gate realm"] == src.region).all(), "gate realm differs from the MEOW realm"

    # gated argmax at the points: disallowed channels get probability 0 (channels missing from the gate: allowed)
    allow = {r: np.array([a[gpos[g]] if g in gpos else True for g in names]) for r, a in gate["allow"].items()}
    is_ch = np.isin(names, genera)
    keep = (pts.gt_live & pts.gt_genus.isin(genera) & pts.source_id.isin(src.index)).to_numpy()
    p, P = pts[keep].reset_index(drop=True), probs[keep].astype(np.float32)
    region = p.source_id.map(src.region).to_numpy()
    base_idx = P.argmax(1)
    gated_idx = base_idx.copy()
    for r in np.unique(region):
        m = region == r
        gated_idx[m] = np.where(allow[r], P[m], -1).argmax(1)
    pl = p.pred_live.to_numpy()
    out = pd.DataFrame({"source_id": p.source_id, "image_id": p.image_id, "region": region, "truth": p.gt_genus})
    for k, idx in (("base", base_idx), ("gated", gated_idx)):
        out[k] = np.where(pl & is_ch[idx], names[idx], "")
    assert (out.base == np.where(pl & np.isin(p.pred_genus.astype(str), genera), p.pred_genus.astype(str), "")).mean() > 0.999

    dense = dense[dense.variant.isin(["base_argmax", "gate_argmax"]) & dense.source_id.isin(src.index)]
    dense = dense[dense.taxon.astype(str).isin(genera)].assign(
        variant=lambda d: d.variant.astype(str).map({"base_argmax": "base", "gate_argmax": "gated"}),
        taxon=lambda d: d.taxon.astype(str))
    removed = {r: sorted(g for g in genera if g in gpos and not gate["allow"][r][gpos[g]]) for r in REGION_ORDER}
    return {"pts": out, "dense": dense.reset_index(drop=True), "src": src, "genera": genera, "gate": removed,
            "img": img[img.source_id.isin(src.index)].reset_index(drop=True)}
