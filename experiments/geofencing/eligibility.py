#!/usr/bin/env python3
"""Which CoralNet test sources are viable for live hard coral and reliably labelled to genus.

Per source, from the annotations mapped through ``--class-to-concepts`` (default ``configs/class_to_concepts.csv``):

- viability, as in ``experiments/coral_cover/eligibility.py``: ``images``, ``points``, ``live_cover`` (share of points
  that are live hard coral: ``order`` scleractinia and ``live`` true) and ``coral_no_order_frac`` (share of points on
  coral-like labels without an order). ``viable`` = >= 100 images, >= 5% live cover, <= 5% coral without an order;
- genus labelling of the live hard coral points: ``live_pts``, ``genus_pts`` (those with a scleractinian genus),
  ``genus_frac``, ``n_genera_50`` (genera with >= 50 live points), ``top_genera``. ``genus_ok`` = viable, >= 500 live
  points, >= 80% of them resolved to genus and >= 3 genera with 50+ points (the rule of the earlier diversity and
  gating notebooks).

Model independent: concept rows are built for ``order__scleractinia``, ``live`` and every scleractinian genus of the
CSV, not for a model's channels, so genera a model has no channel for still count.

Usage (from the repository root):
    python experiments/geofencing/eligibility.py --out experiments/geofencing/outputs/eligibility_test.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from mermaidseg.datasets.coralnet.coralnet_dataset import CoralNetDataset  # noqa: E402
from mermaidseg.datasets.local_cache import setup_local_cache  # noqa: E402
from mermaidseg.evaluation.gt_mapping import build_concept_lookup  # noqa: E402

HARD_CORAL = "order__scleractinia"
LIVE = "live"
MIN_IMAGES, MIN_LIVE_COVER, MAX_CORAL_NO_ORDER = 100, 0.05, 0.05
MIN_LIVE_PTS, MIN_GENUS_FRAC, MIN_GENERA, MIN_GENUS_PTS = 500, 0.8, 3, 50


def scleractinian_genera(csv_path: Path) -> list[str]:
    csv = pd.read_csv(csv_path, dtype=str)
    g = csv.loc[csv["order"].str.lower() == "scleractinia", "genus"].dropna().str.lower()
    return sorted(set(g) - {"not_given", "none"})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--data-config", type=Path, default=_REPO_ROOT / "configs/data_config.yaml")
    p.add_argument("--class-to-concepts", type=Path, default=_REPO_ROOT / "configs/class_to_concepts.csv")
    p.add_argument("--metadata", type=Path, default=_REPO_ROOT / "data/coralnet_dedup/coralnet_source_metadata.csv")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    data = yaml.safe_load(args.data_config.read_text())
    data = data.get("data", data)
    setup_local_cache(data)
    split = (data.get("coralnet") or {}).get(args.split) or {}
    base = CoralNetDataset(whitelist_sources=split.get("whitelist_sources"),
                           image_blacklist=split.get("image_blacklist"),
                           annotation_overrides=split.get("annotation_overrides"),
                           transform=None, split=args.split)
    ann = base.df_annotations

    genera = scleractinian_genera(args.class_to_concepts)
    concepts = [HARD_CORAL, LIVE] + [f"genus__{g}" for g in genera]
    labels = ann["source_label_name"].astype(str).str.lower()
    uniq = labels.unique().tolist()
    lookup = build_concept_lookup("coralnet", uniq, concepts, args.class_to_concepts)
    rows_of = {n: lookup.row(n) for n in uniq}
    hard = {n: int(r[0]) for n, r in rows_of.items()}  # 2 pos, 1 neg, 0 not given
    live = {n: int(r[1]) for n, r in rows_of.items()}
    genus = {n: (genera[int(np.argmax(r[2:] == 2))] if (r[2:] == 2).any() else "") for n, r in rows_of.items()}
    coralish = {n: ("coral" in n or "scleractin" in n or any(w in genera for w in n.replace("_", " ").split()))
                and not any(w in n for w in ("soft", "dead", "not coral", "rubble")) for n in uniq}

    df = pd.DataFrame({"source_id": ann["source_id"].to_numpy(), "image_id": ann["image_id"].to_numpy(),
                       "label": labels.to_numpy()})
    df["live_hard"] = (df.label.map(hard) == 2) & (df.label.map(live) == 2)
    df["coral_no_order"] = (df.label.map(hard) == 0) & df.label.map(coralish)
    df["genus"] = df.label.map(genus)

    rows = []
    for s, d in df.groupby("source_id"):
        lv = d[d.live_hard]
        gc = lv.genus[lv.genus != ""].value_counts()
        rows.append({
            "source_id": int(s), "images": d.image_id.nunique(), "points": len(d),
            "live_cover": d.live_hard.mean(), "coral_no_order_frac": d.coral_no_order.mean(),
            "live_pts": len(lv), "genus_pts": int(gc.sum()), "genus_frac": gc.sum() / max(len(lv), 1),
            "n_genera": len(gc), "n_genera_50": int((gc >= MIN_GENUS_PTS).sum()),
            "top_genus_share": gc.iloc[0] / gc.sum() if len(gc) else np.nan,
            "top_genera": ", ".join(f"{k} {v}" for k, v in gc.head(5).items()),
        })
    out = pd.DataFrame(rows)
    out["viable"] = ((out.images >= MIN_IMAGES) & (out.live_cover >= MIN_LIVE_COVER)
                     & (out.coral_no_order_frac <= MAX_CORAL_NO_ORDER))
    out["genus_ok"] = (out.viable & (out.live_pts >= MIN_LIVE_PTS) & (out.genus_frac >= MIN_GENUS_FRAC)
                       & (out.n_genera_50 >= MIN_GENERA))
    meta = pd.read_csv(args.metadata)[["source_id", "name", "latitude", "longitude"]]
    out = out.merge(meta, on="source_id", how="left")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"{len(out)} sources, {out.viable.sum()} viable, {out.genus_ok.sum()} genus-eligible -> {args.out}")
    print("genus-eligible:", " ".join(map(str, sorted(out.source_id[out.genus_ok]))))


if __name__ == "__main__":
    main()
