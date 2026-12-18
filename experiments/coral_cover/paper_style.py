"""Paper figure style and data for the coral cover figures (``Paper_Figures.ipynb``).

Style as in ``nbs/UseCase_Visualization.ipynb``: Computer Modern serif, the six-colour palette below, light dotted guide
lines, model solid / ground truth dashed, groups labelled "Region (n sources)".
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs"
CSV = HERE.parents[1] / "configs/class_to_concepts.csv"
STEMS = ["pred_final_resmixed_step50000", "pred_final_resmixed_step50000_cover_extra"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "Computer Modern Roman"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,  # cmr10 has no minus glyph; mathtext draws tick-label minus signs
})

COLORS = {"All test data": "#003d3c", "Tropical Atlantic": "#849946", "Western Indo-Pacific": "#99465b",
          "Central Indo-Pacific": "#469984", "Eastern Indo-Pacific": "#5b4699", "Temperate Australasia": "#334267"}
REGION_ORDER = list(COLORS)[1:]
UNASSIGNED = "No Realm Assigned"  # sources whose realm is not certain (see assign_regions.py); only in "All test data"
COLORS[UNASSIGNED] = "#8c8c8c"
OTHER = "darkgray"  # groups that are not highlighted
GUIDE = dict(color="#9db7c9", ls=(0, (1, 2)), lw=0.9, zorder=0)  # light dotted reference lines
EXCLUDE = {}  # source_id -> reason, left out by hand (4721, bleaching labels without an order, is now flagged)
MAX_UNMAPPED = 0.05  # flag sources where more than this share of points are coral labels without an order
LOG_TICKS = [10, 100, 1000, 10_000], ["10", "100", "1,000", "10,000"]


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
    return 30 + 120 * (np.log(n) - np.log(n_min)) / (np.log(n_max) - np.log(n_min))


def unmapped_coral_labels(labels):
    """Labels that look like hard coral but have no order in the concept CSV (no row, or a row without an order).
    Labels that are correctly not live hard coral (octocorals, hydrocorals, algae, dead / turf-covered coral) are not
    counted. Bleached coral is alive, so any label with "bleach" counts as coral (also "bleached" alone and 4721's
    "condition_fully bleached"); "montastrea" is the common misspelling of *Montastraea*. As in
    ``Coral_Cover_FinalResmixed.ipynb`` section 1.2."""
    csv = pd.read_csv(CSV, dtype=str)
    cn = csv[csv.source_dataset_source.str.lower() == "coralnet"].assign(
        label=lambda d: d.source_label_class_name.str.lower()).drop_duplicates("label").set_index("label")
    genera = set(csv.loc[csv["order"].str.lower() == "scleractinia", "genus"].dropna().str.lower()) - {"not_given"}
    genera |= {"montastrea"}  # misspelling of Montastraea used by CoralNet labels
    not_hard = ("soft", "dead", "not coral", "non hard", "non-scleractinian", "rubble", "debris", "octo", "gorgon",
                "hydrocoral", "macroalga", "coralline", "corallina", "turf", "cyanobacteria")
    labels = pd.Series(labels)
    no_order = labels.map(lambda l: l not in cn.index or str(cn.at[l, "order"]).lower() in ("not_given", "nan"))
    coralish = labels.map(lambda l: ("coral" in l or "scleractin" in l or "acropor" in l or "bleach" in l
                                     or any(w in genera for w in l.replace("_", " ").replace(":", " ").split()))
                          and not any(w in l for w in not_hard))
    return set(labels[no_order & coralish])


def unmapped_share():
    """Per source: share of the annotated points that are unmapped coral labels (``unmapped_coral_labels``), for every
    test source with live hard coral. Also used by the genus diversity and geofencing figures."""
    pts = pd.concat([pd.read_parquet(OUT / f"{s}_points.parquet", columns=["source_id", "label"]) for s in STEMS],
                    ignore_index=True)
    return pts.label.isin(unmapped_coral_labels(pts.label.unique())).groupby(pts.source_id).mean()


def flagged_sources():
    """Sources whose ground truth is known to be too low: more than ``MAX_UNMAPPED`` unmapped coral labels."""
    u = unmapped_share()
    return set(u.index[u > MAX_UNMAPPED])


def load_cover(drop_flagged=True, exclude=True):
    """Per-image live hard coral cover (ground truth at the points; model from all pixels in ``model``, at the
    annotated points in ``model_points``) and a per-source table (``model``: all pixels).

    Keeps every source with predictions (all test sources with live hard coral), except ``EXCLUDE`` (if ``exclude``)
    and, if ``drop_flagged``, the flagged sources: ground truth known to be too low, as more than ``MAX_UNMAPPED`` of
    their points are unmapped coral labels (listed in ``outputs/flagged_sources.csv``). ``region`` is the source's
    realm if it is one of ``REGION_ORDER``, else ``UNASSIGNED`` (no certain realm, or another realm). Covers are
    fractions.
    """
    pred = pd.concat([pd.read_parquet(OUT / f"{s}.parquet") for s in STEMS], ignore_index=True)
    region = pd.read_csv(OUT / "source_regions.csv").set_index("source_id").realm
    unmapped = unmapped_share()

    cover = pd.DataFrame({"source_id": pred.source_id, "image_id": pred.image_id,
                          "truth": pred.n_live_gt / pred.n_points, "model": pred.dense_live,
                          "model_points": pred.n_live_pred / pred.n_points})
    cover["region"] = cover.source_id.map(region).where(lambda r: r.isin(REGION_ORDER), UNASSIGNED)
    flagged = unmapped.index[unmapped > MAX_UNMAPPED]
    drop = (set(EXCLUDE) if exclude else set()) | (set(flagged) if drop_flagged else set())
    cover = cover[~cover.source_id.isin(drop)].reset_index(drop=True)
    src = cover.groupby("source_id").agg(region=("region", "first"), images=("image_id", "size"),
                                         truth=("truth", "mean"), model=("model", "mean"))
    src["bias"] = src.model - src.truth
    src["flagged"] = src.index.isin(flagged)
    return cover, src
