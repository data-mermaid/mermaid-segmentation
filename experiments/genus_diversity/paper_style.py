"""Paper figure style and data for the genus / family figures (``Paper_Figures.ipynb``).

Style as in ``experiments/coral_cover/paper_style.py`` (Computer Modern serif, the six-colour palette, light dotted
guide lines, groups labelled "Region (n sources)").

Data: ``cbm_final_resmixed`` step 50k at 768 px, **live hard coral only** (ground truth: label maps to scleractinia
with ``live`` positive; model: order argmax scleractinia and P(live) > 0.5), and **only the genera / families the model
has a concept channel for** (50 of 136 scleractinian genera, 21 of 28 families). An annotated live coral point whose
genus has no channel counts as not resolved to genus.

Sources as in the coral cover figures: realms from ``experiments/coral_cover/outputs/source_regions.csv`` (conservative
assignment), and sources whose ground truth is known to be too low (> 5% unmapped coral labels,
``coral_cover/paper_style.flagged_sources``) are left out (this also removes 4721).

Geofencing (``load_gate``): the gate from ``experiments/geofencing`` (``build_gate.py``: per realm, a genus is allowed
with an iNat research-grade record or a train / val annotation there), applied after prediction: the genus
probabilities of the genera the realm does not allow are set to 0 before the argmax. Genus only (the family head is not
gated).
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
REGIONS_CSV = REPO / "experiments/coral_cover/outputs/source_regions.csv"
GEOFENCE = REPO / "experiments/geofencing/outputs"
GATE = GEOFENCE / "gate_allow.json"
GATE_RUNS = ["pred_final_resmixed_step50000", "pred_final_resmixed_step50000_extra"]
STEMS = ["pred_final_resmixed_step50000", "pred_final_resmixed_step50000_extra"]  # 33 viable + 6 extra sources

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,  # cmr10 has no minus glyph; mathtext draws tick-label minus signs
})

COLORS = {"All test data": "#003d3c", "Tropical Atlantic": "#849946", "Western Indo-Pacific": "#99465b",
          "Central Indo-Pacific": "#469984", "Eastern Indo-Pacific": "#5b4699", "Temperate Australasia": "#334267"}
REGION_ORDER = list(COLORS)[1:]
LEVEL_COLOR = {"genus": "#003d3c", "family": "#849946"}  # two-panel convention: main teal / olive
OTHER = "darkgray"
GUIDE = dict(color="#9db7c9", ls=(0, (1, 2)), lw=0.9, zorder=0)
MIN_LIVE_POINTS, MIN_RESOLVED, MIN_TAXA_50 = 500, 0.80, 3  # reliably labelled at a level
TAU = 0.01  # a taxon is present in an image (all pixels) when at least this share of the image's pixels
MISSING = {"", "not_given", "none", "nan"}
LEVELS = ("genus", "family")
PLURAL = {"genus": "genera", "family": "families"}


def _coral_cover_style():
    spec = importlib.util.spec_from_file_location("coral_cover_paper_style",
                                                  REPO / "experiments/coral_cover/paper_style.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def flagged_sources():
    """Sources left out as in the coral cover figures (> 5% unmapped coral labels)."""
    return _coral_cover_style().flagged_sources()


def spread(y, gap, iters=200):
    """Move label positions y apart until neighbours are at least gap apart, each pair pushed symmetrically."""
    y = np.array(y, dtype=float)
    order = np.argsort(y)
    for _ in range(iters):
        ys = y[order]
        overlap = np.maximum(gap - np.diff(ys), 0) / 2
        if not overlap.any():
            break
        ys[:-1] -= overlap
        ys[1:] += overlap
        y[order] = ys
    return y


def size_by_images(n, n_min, n_max):
    """Marker area (pt²) on a log scale of the number of images: 30 at n_min, 150 at n_max."""
    return 30 + 120 * (np.log(n) - np.log(n_min)) / (np.log(max(n_max, n_min + 1)) - np.log(n_min))


def channel_taxa():
    """Scleractinian genera / families with a concept channel in the model."""
    csv = pd.read_csv(CSV, dtype=str)
    scler = csv[csv["order"].str.lower() == "scleractinia"]
    names = set(json.loads(CONCEPTS.read_text()).values())
    return {lvl: sorted(t for t in set(scler[lvl].dropna().str.lower()) - MISSING if f"{lvl}__{t}" in names)
            for lvl in LEVELS}


def load():
    """Points, all-pixel shares, images and a per-source table, for the sources reliably labelled at either level.

    Eligibility (``<lvl>_ok``) uses all annotated taxa, as in the comparison notebooks: it is about how well a source is
    labelled. Scoring then uses only the channel taxa. Returns ``pts`` (one row per annotated point, live coral columns, ``gt_<lvl>`` / ``pred_<lvl>`` set to "" when the
    taxon has no channel), ``dense`` (per image, level and channel taxon: share of pixels predicted live coral of
    that taxon), ``img`` (per image) and ``src`` (per source: region, images, live points, ``genus_ok`` /
    ``family_ok``; flagged sources are dropped), plus the channel taxa.
    """
    ch = channel_taxa()
    stems = [s for s in STEMS if (OUT / f"{s}.parquet").exists()]
    cols = ["source_id", "image_id", "gt_live", "pred_live", "gt_genus", "gt_family", "pred_genus", "pred_family"]
    pts = pd.concat([pd.read_parquet(OUT / f"{s}.parquet", columns=cols) for s in stems], ignore_index=True)
    dense = pd.concat([pd.read_parquet(OUT / f"{s}_dense.parquet") for s in stems], ignore_index=True)
    img = pd.concat([pd.read_parquet(OUT / f"{s}_images.parquet") for s in stems], ignore_index=True)
    dense = dense[dense.level.isin(LEVELS)]
    dense = dense[[t in ch[l] for l, t in zip(dense.level, dense.taxon.astype(str))]]
    csv = pd.read_csv(CSV, dtype=str)
    scler = csv[csv["order"].str.lower() == "scleractinia"]
    all_taxa = {lvl: set(scler[lvl].dropna().str.lower()) - MISSING for lvl in LEVELS}
    regions = pd.read_csv(REGIONS_CSV).set_index("source_id").realm
    flagged = flagged_sources()
    live = pts[pts.gt_live]
    rows = []
    for s, d in live.groupby("source_id"):
        row = {"source_id": s, "region": regions.get(s), "images": int((img.source_id == s).sum()), "live points": len(d)}
        for lvl in LEVELS:
            t = d[f"gt_{lvl}"].astype(str).str.lower()
            vc = t[t.isin(all_taxa[lvl])].value_counts()  # eligibility: all annotated taxa (labelling quality)
            row[f"{lvl} resolved"] = vc.sum() / len(d)
            row[f"{lvl} taxa"] = len(vc)
            row[f"{lvl} channel share"] = vc[vc.index.isin(ch[lvl])].sum() / max(vc.sum(), 1)
            row[f"{lvl}_ok"] = bool(len(d) >= MIN_LIVE_POINTS and vc.sum() / len(d) >= MIN_RESOLVED
                                    and (vc >= 50).sum() >= MIN_TAXA_50)
        rows.append(row)
    src = pd.DataFrame(rows).set_index("source_id")
    src["flagged"] = src.index.isin(list(flagged))
    print("left out (> 5% unmapped coral labels): "
          f"{sorted(src.index[src.flagged & (src.genus_ok | src.family_ok) & src.region.isin(REGION_ORDER)])}")
    src = src[(src.genus_ok | src.family_ok) & src.region.isin(REGION_ORDER) & ~src.flagged]
    # scoring: only taxa with a channel; other annotated taxa count as not resolved to the level
    for lvl in LEVELS:
        for c in (f"gt_{lvl}", f"pred_{lvl}"):
            v = pts[c].astype(str).str.lower()
            pts[c] = v.where(v.isin(ch[lvl]), "")
    keep = pts.source_id.isin(src.index)
    return (pts[keep].reset_index(drop=True), dense[dense.source_id.isin(src.index)].reset_index(drop=True),
            img[img.source_id.isin(src.index)].reset_index(drop=True), src, ch)


def place_labels(ax, items, fontsize=8, pad_pt=4, iters=400, **text_kw):
    """Label points without overlaps: each label starts right of its point (left of it near the right edge) and
    overlapping labels are pushed apart vertically; a thin leader line is drawn when a label moved.

    items: (text, x, y, colour) in data coordinates. Call after the axes limits and the figure layout are final.
    """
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


def taxon_name(t):
    """Display name of a taxon from the concept CSV (e.g. "turbinaria_coral" -> "Turbinaria")."""
    return t.replace("_coral", "").replace(" coral", "").capitalize()


def load_gate(src, genera):
    """Geofencing data for the sources in ``src`` (genus level, channel genera only).

    Returns a dict:
    - ``dense``: per image, variant (``base`` = plain argmax, the same pixels as ``load()``'s genus shares; ``gated``)
      and channel genus: share of the image's pixels predicted live coral of that genus;
    - ``points``: annotated live coral points with a channel genus: ``source_id``, ``image_id``, ``truth``, ``base``
      and ``gated`` (predicted genus, "" when not predicted live coral or not a channel genus);
    - ``allowed``: realm -> set of channel genera the gate allows (genera without any record are always allowed).
    """
    gate = json.loads(GATE.read_text())
    gpos = {g: i for i, g in enumerate(gate["genera"])}
    allowed = {r: {g for g in genera if g not in gpos or gate["allow"][r][gpos[g]]} for r in REGION_ORDER}
    runs = [GEOFENCE / r for r in GATE_RUNS]
    sources = set(src.index)
    dense = pd.concat([pd.read_parquet(r / "dense.parquet") for r in runs], ignore_index=True)
    dense = dense[dense.variant.isin(["base_argmax", "gate_argmax"]) & dense.source_id.isin(sources)]
    dense = dense.assign(variant=dense.variant.astype(str).map({"base_argmax": "base", "gate_argmax": "gated"}),
                         taxon=dense.taxon.astype(str))
    dense = dense[dense.taxon.isin(genera)].reset_index(drop=True)

    names = np.array(json.loads((runs[0] / "genus_names.json").read_text()))
    p = pd.concat([pd.read_parquet(r / "points.parquet") for r in runs], ignore_index=True)
    P = np.concatenate([np.load(r / "genus_probs.npy") for r in runs])
    p["gt_genus"] = p.gt_genus.astype(str).str.lower()
    keep = (p.gt_live & p.gt_genus.isin(genera) & p.source_id.isin(sources)).to_numpy()
    p, P = p[keep].reset_index(drop=True), P[keep].astype(np.float32)
    region = p.source_id.map(src.region).to_numpy()
    allow = {r: np.array([n in allowed[r] or n not in genera and (n not in gpos or gate["allow"][r][gpos[n]])
                          for n in names]) for r in REGION_ORDER}
    base_idx, gated_idx = P.argmax(1), P.argmax(1)
    for r in np.unique(region):
        m = region == r
        gated_idx[m] = np.where(allow[r], P[m], -1).argmax(1)
    is_ch, live = np.isin(names, genera), p.pred_live.to_numpy()
    points = pd.DataFrame({"source_id": p.source_id, "image_id": p.image_id, "truth": p.gt_genus})
    for k, idx in (("base", base_idx), ("gated", gated_idx)):
        points[k] = np.where(live & is_ch[idx], names[idx], "")
    return {"dense": dense, "points": points, "allowed": allowed}
