#!/usr/bin/env python3
"""Write the geographic gate (``gate_allow.json``) from the genus x realm presence matrices.

Gate ``gate iNat+ann``: in MEOW realm *r* a genus is allowed if it has >= 1 iNat research-grade observation in *r*
(``genus_realm_presence.csv``) or >= 1 annotated point in a used CoralNet train/val source of *r*
(``genus_realm_presence_combined.csv``, both from ``iNat_Genus_Realm_Presence.ipynb``). Genera with no data anywhere
(no iNat records and no annotations) and ``none`` are always allowed, i.e. never gated.

The gate is keyed by genus **name** and covers every genus of the concept CSV, so it fits any model: ``predict.py``
looks up each of the model's genus channels by name. Test labels are never used: the annotation part only reads train
and val sources.

Output JSON: ``genera`` (names), ``allow`` (realm -> list of bools aligned to ``genera``), ``source_realm`` (test source
-> realm, from ``coral_cover/outputs/source_regions.csv``),
``never_gated`` (the no-data genera). Same format as the earlier ``inat/data/gating/gate_allow.json``, which
``--compare`` checks against (by genus name).

Usage (from the repository root):
    python experiments/geofencing/build_gate.py --compare experiments/geofencing/data/gate_allow_old.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

REALMS = ["Tropical Atlantic", "Western Indo-Pacific", "Central Indo-Pacific", "Eastern Indo-Pacific",
          "Temperate Australasia"]
# Test source -> realm: the conservative assignment of the coral cover figures (coordinates, or a place named in the
# source's name / description; experiments/coral_cover/assign_regions.py). Sources without a certain realm are not gated.
SOURCE_REGIONS = HERE.parent / "coral_cover/outputs/source_regions.csv"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--matrices", type=Path, default=HERE / "outputs", help="outputs of iNat_Genus_Realm_Presence.ipynb")
    p.add_argument("--out", type=Path, default=HERE / "outputs/gate_allow.json")
    p.add_argument("--compare", type=Path, default=None, help="an earlier gate file to diff against (by genus name)")
    args = p.parse_args()

    comb = pd.read_csv(args.matrices / "genus_realm_presence_combined.csv", index_col="genus").astype(bool)
    counts = pd.read_csv(args.matrices / "genus_realm_counts.csv", index_col="genus").reindex(comb.index)
    ann = pd.read_csv(args.matrices / "genus_realm_annotation_points.csv", index_col="genus").reindex(comb.index)
    genera = sorted(comb.index) + ["none"]
    comb = comb.reindex(genera, fill_value=False)
    no_data = ((counts.sum(axis=1) == 0) & (ann.sum(axis=1) == 0)).reindex(genera, fill_value=True).to_numpy()

    reg = pd.read_csv(SOURCE_REGIONS)
    source_realm = {int(s): r for s, r in zip(reg.source_id, reg.realm) if r in REALMS}
    print(f"{len(source_realm)} test sources with a realm; without one (not gated): "
          f"{sorted(set(reg.source_id) - set(source_realm))}")
    allow = {r: (comb[r].to_numpy() | no_data).tolist() for r in REALMS}
    gate = {"genera": genera, "allow": allow, "source_realm": {str(s): r for s, r in source_realm.items()},
            "never_gated": [g for g, nd in zip(genera, no_data) if nd]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(gate))
    print(f"{len(genera)} genera ({int(no_data.sum())} never gated: {', '.join(gate['never_gated'])}) -> {args.out}")
    for r in REALMS:
        print(f"  {r:22s} allows {int(np.sum(allow[r]))}")

    if args.compare:
        old = json.loads(args.compare.read_text())
        og = old["genera"]
        common = sorted(set(og) & set(genera))
        print(f"vs {args.compare.name}: genera only new {sorted(set(genera) - set(og))}, only old {sorted(set(og) - set(genera))}")
        for r in REALMS:
            a = dict(zip(genera, allow[r]))
            b = dict(zip(og, old["allow"][r]))
            diff = [g for g in common if a[g] != b[g]]
            print(f"  {r:22s} cells changed: {len(diff)}" + (f" ({', '.join(diff)})" if diff else ""))
        same_src = {k: v for k, v in old["source_realm"].items()} == gate["source_realm"]
        print(f"  source -> realm identical: {same_src}")


if __name__ == "__main__":
    main()
