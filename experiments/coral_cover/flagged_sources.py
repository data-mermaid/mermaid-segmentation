#!/usr/bin/env python3
"""Table of the sources whose ground truth is too low: more than ``MAX_UNMAPPED`` of their points are coral labels
without an order in the concept CSV (``paper_style.unmapped_coral_labels``). These sources are left out of the paper
figures, as are the sources in ``paper_style.EXCLUDE`` (added here too).

Writes ``outputs/flagged_sources.csv``: one row per source, with its unmapped labels (points and the share the model
predicts as live hard coral), the current bias and the approximate bias once those points count as live hard coral
(bias minus the unmapped share), and an empty ``comment`` column.

Usage (from the repository root):
    python experiments/coral_cover/flagged_sources.py
"""

from __future__ import annotations

import pandas as pd

from paper_style import EXCLUDE, HERE, MAX_UNMAPPED, OUT, STEMS, load_cover, unmapped_coral_labels

METADATA = HERE.parents[1] / "data/coralnet_dedup/coralnet_source_metadata.csv"


def main() -> None:
    _, src = load_cover(drop_flagged=False, exclude=False)
    pts = pd.concat([pd.read_parquet(OUT / f"{s}_points.parquet", columns=["source_id", "label", "pred_live_hard"])
                     for s in STEMS], ignore_index=True)
    meta = pd.read_csv(METADATA).set_index("source_id")
    unmapped = unmapped_coral_labels(pts.label.unique())

    rows = []
    for sid in [*src.index[src.flagged], *EXCLUDE]:
        d = pts[pts.source_id == sid]
        u = d[d.label.isin(unmapped)]
        stats = u.groupby("label").agg(points=("label", "size"), pred=("pred_live_hard", "mean"))
        stats = stats.sort_values("points", ascending=False)
        share = len(u) / len(d)
        s = src.loc[sid]
        rows.append({
            "source_id": sid, "name": meta.name.get(sid), "region": s.region, "images": s.images, "points": len(d),
            "unmapped_points": len(u), "unmapped_share_pct": round(100 * share, 1),
            "truth_pct": round(100 * s.truth, 1), "model_pct": round(100 * s.model, 1),
            "bias_pp": round(100 * s.bias, 1), "bias_after_fix_pp_approx": round(100 * (s.bias - share), 1),
            "reason": EXCLUDE.get(sid, f"more than {MAX_UNMAPPED:.0%} of points are coral labels without an order"),
            "unmapped_labels": "; ".join(f"{l} ({r.points:,} pts, {r.pred:.0%} pred. live hard coral)"
                                         for l, r in stats.iterrows()),
            "coralnet_url": f"https://coralnet.ucsd.edu/source/{sid}/", "comment": "",
        })
    out = pd.DataFrame(rows).sort_values("unmapped_share_pct", ascending=False)
    out.to_csv(OUT / "flagged_sources.csv", index=False)
    print(out.drop(columns=["unmapped_labels", "coralnet_url", "comment", "reason"]).to_string(index=False))
    print(f"-> {OUT / 'flagged_sources.csv'}")


if __name__ == "__main__":
    main()
