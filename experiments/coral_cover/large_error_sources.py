#!/usr/bin/env python3
"""Table of the paper sources whose live hard coral cover error (model from all pixels minus ground truth) is larger
than ``MAX_BIAS``, with a diagnosis from the annotated points.

Per source: the bias from all pixels and at the annotated points (a large gap between the two means the points do not
sample the image like the model's all-pixel estimate does), the false positives (points not annotated live hard coral
but predicted so) and false negatives (annotated live hard coral, predicted not) with their labels, the predicted
order of the false negatives, the share of points with unmapped coral labels or bleached-coral labels without a row
in the concept CSV (both count as not live hard coral), and a hand-written ``category`` / ``likely_reason``
(``REASONS``; re-check them when the data change).

Writes ``outputs/large_error_sources.csv`` (with an empty ``comment`` column).

Usage (from the repository root):
    python experiments/coral_cover/large_error_sources.py
"""

from __future__ import annotations

import pandas as pd

from paper_style import CSV, HERE, OUT, STEMS, load_cover, unmapped_coral_labels

METADATA = HERE.parents[1] / "data/coralnet_dedup/coralnet_source_metadata.csv"
MAX_BIAS = 0.05

MODEL_MISS = "Model: misses live coral"
AREA = "Source: annotated area differs from the full image"
BLEACHED = "Labels: bleached coral counted as not live"
DEAD = "Model or labels: dead coral / turf predicted as live coral"
MILLEPORA = "Model: fire coral predicted as hard coral"

# source_id -> (category, likely reason). From the point diagnostics below.
REASONS = {
    4584: (MODEL_MISS, "Porites compressa (201 of 236 missed points) predicted as no organism; 23 images only."),
    7116: (AREA, "At the points the model is close (+2.4 pp), but from all pixels it is −19.6 pp. With simple random "
                 "points the two should agree, so the points probably only cover part of the image (CoralNet "
                 "annotation-area margins?). Check the images."),
    3295: (MODEL_MISS, "Coral (Porites, Montipora, Acropora, Favia, Pavona) predicted as coralline algae; 21 images, "
                       "no realm, unknown origin."),
    6673: (MODEL_MISS, "All missed points are the generic 'hard coral', predicted as no organism or coralline algae. "
                       "A seaweed survey ('Counting Seaweeds'): coral may be partly overgrown or the label used broadly."),
    6494: (MODEL_MISS, "Orbicella and Agaricia predicted as no organism (also in previous models)."),
    2955: (MODEL_MISS, "Generic 'hard coral' (3,055 points) mostly predicted as no organism; 'substrate: consolidated' "
                       "partly predicted as live coral. 1,268 images, so it carries weight in the survey curves."),
    7078: (MODEL_MISS, "Porites astreoides predicted as no organism; 40 images."),
    3011: (AREA, "At the points the model is close (+0.7 pp), but from all pixels it is −5.3 pp: the stratified "
                 "10 x 10 grid probably does not cover the whole image. Some rubble predicted as live coral."),
    2682: (DEAD, "Turf algae (678 points) predicted as live coral, in the turbid Heʻeia fish pond; also bleached "
                 "Porites compressa / Montipora capitata without a CSV row (0.5% of points)."),
    4532: (DEAD, "Rubble, 'other', recent dead coral and dead coral with turf predicted as live coral. Lampung student "
                 "source: model error or ambiguous annotation."),
    5100: (BLEACHED, "Bleaching monitoring: 'bleached montastrea cavernosa', 'bleached', 'bleached orbicella' have no "
                     "CSV row (4.1% of points incl. other unmapped labels); the model calls them live."),
    6369: (BLEACHED, "'bleached orbicella' (no CSV row) and dead coral predicted as live coral."),
    5492: (BLEACHED, "'bleached montastrea cavernosa' (no CSV row; 5.8% of points incl. other unmapped labels) "
                     "predicted as live coral."),
    4982: (BLEACHED, "Dead coral and bleached Montastraea (no CSV row) predicted as live coral."),
    1781: (MILLEPORA, "Millepora (fire coral, a hydrozoan; 131 points) predicted as live hard coral."),
    5493: (BLEACHED, "Bleached Montastraea / Pseudodiploria and unbleached 'pseudodiploria' (no CSV rows; 7.5% of "
                     "points) predicted as live coral."),
    5761: (DEAD, "'other', turf algae, Millepora and dead coral with turf predicted as live coral. Lampung student "
                 "source: model error or ambiguous annotation."),
    7391: (DEAD, "Dead coral with turf algae, recent dead coral and turf predicted as live coral (24.5% of points). "
                 "Lampung student exam practice ('Latihan Praktikum Ujian'): model or annotation."),
}


def top(labels: pd.Series, k: int = 5) -> str:
    return "; ".join(f"{l} ({n:,})" for l, n in labels.value_counts().head(k).items())


def main() -> None:
    cover, src = load_cover()
    meta = pd.read_csv(METADATA).set_index("source_id")
    pts = pd.concat([pd.read_parquet(OUT / f"{s}_points.parquet") for s in STEMS], ignore_index=True)
    pts["is_gt"] = (pts.gt_code == 2) & (pts.gt_live_code == 2)
    csv = pd.read_csv(CSV, dtype=str)
    rows_csv = set(csv[csv.source_dataset_source.str.lower() == "coralnet"].source_label_class_name.str.lower())
    unmapped = unmapped_coral_labels(pts.label.unique())
    unmapped |= {l for l in pts.label.unique() if "bleach" in l and l not in rows_csv}
    at_points = cover.groupby("source_id").model_points.mean()

    rows = []
    for sid, s in src[src.bias.abs() > MAX_BIAS].sort_values("bias").iterrows():
        d = pts[pts.source_id == sid]
        fp, fn = d[~d.is_gt & d.pred_live_hard], d[d.is_gt & ~d.pred_live_hard]
        category, reason = REASONS.get(sid, ("", ""))
        rows.append({
            "source_id": sid, "name": meta.name.get(sid), "region": s.region, "images": s.images, "points": len(d),
            "point_generation": meta.point_generation.get(sid), "truth_pct": round(100 * s.truth, 1),
            "model_pct": round(100 * s.model, 1), "bias_pp": round(100 * s.bias, 1),
            "bias_at_points_pp": round(100 * (at_points[sid] - s.truth), 1),
            "false_pos_pct": round(100 * len(fp) / len(d), 1), "false_pos_labels": top(fp.label),
            "false_neg_pct": round(100 * len(fn) / len(d), 1), "false_neg_labels": top(fn.label),
            "false_neg_predicted_as": top(fn.pred_order.replace("none", "no organism"), 3),
            "unmapped_or_bleached_pct": round(100 * d.label.isin(unmapped).mean(), 1),
            "category": category, "likely_reason": reason,
            "description": str(meta.description.get(sid, ""))[:200].replace("\n", " "),
            "coralnet_url": f"https://coralnet.ucsd.edu/source/{sid}/", "comment": "",
        })
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "large_error_sources.csv", index=False)
    missing = set(out.source_id) - set(REASONS)
    print(out[["source_id", "region", "images", "bias_pp", "bias_at_points_pp", "category"]].to_string(index=False))
    print(f"-> {OUT / 'large_error_sources.csv'}" + (f"; no reason yet for {sorted(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
