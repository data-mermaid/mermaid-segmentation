#!/usr/bin/env python3
"""Genus predictions of one checkpoint for geographic gating: genus softmax at the points, gated all-pixel shares.

One forward pass per image (same preprocessing and point sampling as ``evaluate.py``) on the given CoralNet sources.
Live hard coral (``order__scleractinia`` and ``live``): annotated when both concepts are positive; predicted when the
order head's argmax is scleractinia and ``P(live) > 0.5``. The genus comes from the genus head (one softmax over the
model's genus channels, incl. ``genus__none``).

Writes to ``--out-dir``:

- ``points.parquet``: one row per annotated point: ``source_id``, ``image_id``, ``gt_live``, ``pred_live``,
  ``gt_genus`` (annotated genus, any phylum, "" if none) and ``pred_genus`` (ungated argmax);
- ``genus_probs.npy`` (float16, points x genus channels) and ``genus_names.json`` (channel names, ``genus__`` removed):
  the ungated genus softmax at every point, so the notebook can apply any gate and threshold;
- ``dense.parquet``: one row per image, variant and hard coral genus with any pixels: ``share`` of all pixels that are
  predicted live hard coral of that genus, for four variants: ``base_argmax`` (plain argmax), ``base_thresh`` (argmax
  if its probability > ``--thresh``, else "uncertain"), ``gate_argmax`` / ``gate_thresh`` (the same after gating);
- ``dense_images.parquet``: one row per image: ``n_points``, ``dense_live`` (share of pixels predicted live hard coral)
  and per variant ``unc_<variant>`` (share of pixels that are live hard coral but "uncertain").

**Gating** (``--allow``, from ``build_gate.py``): the genera the source's realm does not allow get probability 0 and the
rest are renormalized. The gate is looked up by genus **name**, so it works for any genus head (the final model has
132 genus channels after concept removal, the previous one 367). A channel missing from the gate file is never gated.

**Ground truth** comes from ``--class-to-concepts`` (default ``configs/class_to_concepts.csv``). ``gt_genus`` is taken
over every genus of the CSV, not only the model's channels: the concept rows get an extra column for each CSV genus
the model has no channel for. So two models with different genus heads get identical point files, and annotated
genera a model cannot predict still appear in the ground truth.

Usage (from the repository root; see slurm/predict.sbatch):
    python experiments/geofencing/predict.py --sources 290 1990 ... \
        --checkpoint /path/to/cbm_final_resmixed/model_step50000 --resolution 768 --batch-size 2 \
        --allow experiments/geofencing/outputs/gate_allow.json --out-dir experiments/geofencing/outputs/pred_final
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO_ROOT), str(_REPO_ROOT / "demo")]

from inference import build_model, load_artifacts  # noqa: E402  (demo module)

from mermaidseg.datasets.coralnet.coralnet_dataset import CoralNetDataset  # noqa: E402
from mermaidseg.datasets.local_cache import setup_local_cache  # noqa: E402
from mermaidseg.evaluation.gt_mapping import build_concept_lookup  # noqa: E402
from mermaidseg.evaluation.point_datasets import PointEvalDataset, _collate, _worker_init  # noqa: E402
from mermaidseg.evaluation.predictor import CBMPredictor  # noqa: E402

HARD_CORAL = "order__scleractinia"
LIVE = "live"
LIVE_THRESHOLD = 0.5  # binary concepts are positive when prob > threshold (as in evaluation.metrics)
VARIANTS = ("base_argmax", "base_thresh", "gate_argmax", "gate_thresh")


def _stub_missing_pickled_modules() -> None:
    """Let checkpoints load whose pickled training config references modules this checkout lacks.

    ``cbm_final_resmixed`` stores its training transform (``mermaidseg.datasets.multi_resolution``, only in the
    training checkout) in the checkpoint's config dict. Inference does not use it, so any class from such a module is
    unpickled as an inert placeholder. A module that exists here is imported as usual.
    """
    import importlib
    import types

    for name in ("mermaidseg.datasets.multi_resolution",):
        try:
            importlib.import_module(name)
        except ModuleNotFoundError:
            mod = types.ModuleType(name)
            mod.__getattr__ = lambda attr, _m=name: type(attr, (), {"__module__": _m})
            sys.modules[name] = mod


class _NoClassLookup:
    """Class ids are not needed here; the dataset only requires the interface."""

    @staticmethod
    def class_id(_name: str) -> int:
        return 0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--sources", type=int, nargs="+", required=True)
    p.add_argument("--allow", type=Path, required=True, help="gate file from build_gate.py")
    p.add_argument("--thresh", type=float, default=0.5)
    p.add_argument("--data-config", type=Path, default=_REPO_ROOT / "configs/data_config.yaml")
    p.add_argument("--concept-id2name", type=Path, default=None,
                   help="the model's channel names (default: concept_id2name.json next to the checkpoint)")
    p.add_argument("--class-to-concepts", type=Path, default=_REPO_ROOT / "configs/class_to_concepts.csv",
                   help="concept CSV for the ground truth")
    p.add_argument("--model-config", type=Path, default=_REPO_ROOT / "configs/model_config_cbm_dpt_lora_vitl.yaml",
                   help="architecture; the input size is set by --resolution")
    p.add_argument("--resolution", type=int, default=768)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    if args.concept_id2name is None:
        args.concept_id2name = Path(args.checkpoint).parent / "concept_id2name.json"

    data = yaml.safe_load(args.data_config.read_text())
    data = data.get("data", data)
    setup_local_cache(data)
    split = (data.get("coralnet") or {}).get(args.split) or {}
    base = CoralNetDataset(whitelist_sources=args.sources, image_blacklist=split.get("image_blacklist"),
                           annotation_overrides=split.get("annotation_overrides"), transform=None, split=args.split)

    id2name = json.loads(args.concept_id2name.read_text())
    concept_names = [id2name[k] for k in sorted(id2name, key=int)]
    n_ch = len(concept_names)
    order_idx = [i for i, n in enumerate(concept_names) if n.startswith("order__")]
    hard_in_order = [concept_names[i] for i in order_idx].index(HARD_CORAL)
    live_ch = concept_names.index(LIVE)
    hard_ch = concept_names.index(HARD_CORAL)
    g_idx = [i for i, n in enumerate(concept_names) if n.startswith("genus__")]
    g_names = np.array([concept_names[i].removeprefix("genus__") for i in g_idx])
    n_g = len(g_idx)

    # Ground-truth genus over every CSV genus: extra concept columns (after the model's channels) for CSV genera
    # without a channel. The model only ever sees the first n_ch columns.
    csv = pd.read_csv(args.class_to_concepts, dtype=str)
    csv_genera = sorted(set(csv["genus"].dropna().str.lower()) - {"not_given", "not given", "", "nan"})
    extra = [f"genus__{g}" for g in csv_genera if f"genus__{g}" not in concept_names]
    gt_concepts = concept_names + extra
    gt_g_cols = g_idx + list(range(n_ch, len(gt_concepts)))
    gt_g_names = np.array([gt_concepts[i].removeprefix("genus__") for i in gt_g_cols])
    taxa = set(csv.loc[csv["order"].str.lower() == "scleractinia", "genus"].dropna().str.lower()) - {"not_given", "none"}
    keep = np.isin(g_names, list(taxa))  # hard coral genus channels, for the dense shares
    print(f"{n_g} genus channels ({int(keep.sum())} hard coral); {len(extra)} CSV genera without a channel "
          f"({len(set(g.removeprefix('genus__') for g in extra) & taxa)} hard coral)", flush=True)

    gate = json.loads(args.allow.read_text())
    gpos = {g: i for i, g in enumerate(gate["genera"])}
    not_in_gate = [g for g in g_names if g not in gpos]
    if not_in_gate:
        print(f"genus channels missing from the gate (never gated): {not_in_gate}", flush=True)
    allow_by_source = {}
    for s, r in gate["source_realm"].items():
        a = gate["allow"][r]
        allow_by_source[int(s)] = np.array([a[gpos[g]] if g in gpos else True for g in g_names], dtype=bool)
    missing = sorted(set(args.sources) - set(allow_by_source))
    if missing:  # kept in the outputs; their gated variants equal the base ones
        print(f"sources without a realm (not gated): {missing}", flush=True)
    no_gate = np.ones(n_g, dtype=bool)

    labels = base.df_annotations["source_label_name"].astype(str).str.lower().unique().tolist()
    concept_lookup = build_concept_lookup("coralnet", labels, gt_concepts, args.class_to_concepts)
    size = (args.resolution, args.resolution)
    ds = PointEvalDataset(base, "source_id", ["image_id"], size, _NoClassLookup(), concept_lookup)

    device = torch.device("cuda")
    _stub_missing_pickled_modules()
    artifacts = load_artifacts(
        checkpoint=args.checkpoint,
        model_config=args.model_config,
        id2label=_REPO_ROOT / "demo/id2label.json",
        concept_id2name=args.concept_id2name,
    )
    predictor = CBMPredictor(build_model(artifacts, device), input_size=size, device=device, amp=True)
    loader = DataLoader(ds, batch_size=args.batch_size, num_workers=args.num_workers,
                        collate_fn=_collate, worker_init_fn=_worker_init)
    UNC, NOT_LIVE = n_g, n_g + 1  # extra bins

    dense_rows, image_rows, points, probs_out = [], [], [], []
    img_idx = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            _, probs = predictor.forward_probs(batch["images"])
            nb = probs.shape[0]
            metas = [ds.df_images.iloc[img_idx + b] for b in range(nb)]
            img_idx += nb
            live = (probs[:, order_idx].argmax(dim=1) == hard_in_order) & (probs[:, live_ch] > LIVE_THRESHOLD)
            n_pix = live[0].numel()
            g = probs[:, g_idx].float()  # (B, G, H, W)
            allow = torch.from_numpy(np.stack([allow_by_source.get(int(m["source_id"]), no_gate)
                                               for m in metas])).to(device)
            labels_v = {}
            for kind, mask in (("base", torch.ones_like(allow)), ("gate", allow)):
                m = mask[:, :, None, None]
                top = torch.where(m, g, torch.full_like(g, -1.0)).max(dim=1)
                conf = top.values / (g * m).sum(dim=1).clamp_min(1e-12)
                labels_v[f"{kind}_argmax"] = top.indices
                labels_v[f"{kind}_thresh"] = torch.where(conf > args.thresh, top.indices,
                                                         torch.full_like(top.indices, UNC))
            counts = {}
            for v, lab in labels_v.items():
                lab = torch.where(live, lab, torch.full_like(lab, NOT_LIVE))
                counts[v] = torch.stack([torch.bincount(a.flatten(), minlength=n_g + 2) for a in lab]).cpu().numpy()
            dense_live = live.float().mean(dim=(1, 2)).cpu().numpy()
            for b, meta in enumerate(metas):
                if not batch["ok"][b] or batch["rows"][b].shape[0] == 0:
                    continue
                sid, iid = int(meta["source_id"]), int(meta["image_id"])
                row = {"source_id": sid, "image_id": iid, "n_points": int(batch["rows"][b].shape[0]),
                       "dense_live": float(dense_live[b])}
                for v in VARIANTS:
                    c = counts[v][b]
                    row[f"unc_{v}"] = float(c[UNC] / n_pix)
                    for j in np.flatnonzero(keep & (c[:n_g] > 0)):
                        dense_rows.append((sid, iid, v, g_names[j], float(c[j] / n_pix)))
                image_rows.append(row)
                rows = np.asarray(batch["concept_rows"][b])
                at = predictor.sample_at_points(probs[b], batch["rows"][b], batch["cols"][b], batch["H"][b],
                                                batch["W"][b])
                gp = at[g_idx].T.float().cpu().numpy()  # (points, genera)
                pos = rows[:, gt_g_cols] == 2
                points.append(pd.DataFrame({
                    "source_id": sid, "image_id": iid,
                    "gt_live": (rows[:, hard_ch] == 2) & (rows[:, live_ch] == 2),
                    "pred_live": ((at[order_idx].argmax(dim=0) == hard_in_order)
                                  & (at[live_ch] > LIVE_THRESHOLD)).cpu().numpy(),
                    "gt_genus": np.where(pos.any(axis=1), gt_g_names[pos.argmax(axis=1)], ""),
                    "pred_genus": g_names[gp.argmax(axis=1)]}))
                probs_out.append(gp.astype(np.float16))
            if bi % 500 == 0:
                print(f"batch {bi}, {img_idx}/{len(ds)} images", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(dense_rows, columns=["source_id", "image_id", "variant", "taxon", "share"])
    for c in ("variant", "taxon"):
        d[c] = d[c].astype("category")
    d.to_parquet(args.out_dir / "dense.parquet", index=False)
    pd.DataFrame(image_rows).to_parquet(args.out_dir / "dense_images.parquet", index=False)
    pd.concat(points, ignore_index=True).to_parquet(args.out_dir / "points.parquet", index=False)
    np.save(args.out_dir / "genus_probs.npy", np.concatenate(probs_out))
    (args.out_dir / "genus_names.json").write_text(json.dumps(g_names.tolist()))
    print(f"{len(image_rows)} images, {sum(len(x) for x in points)} points, {len(d)} dense rows -> {args.out_dir}")


if __name__ == "__main__":
    main()
