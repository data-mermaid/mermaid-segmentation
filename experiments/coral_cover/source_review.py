"""Manual review of the coral cover sources with a large error (``Source_Review.ipynb``, widget in
``review_widget.py``).

For each source, up to ``N_IMAGES`` random images are predicted with the paper model (``cbm_final_resmixed`` step 50k
at 768 px) and the paper's rule: a pixel or point is live hard coral when the order head's argmax is scleractinia and
P(live) > 0.5 (as ``predict.py``). Ground truth: the point's label maps to scleractinia and live in
``configs/class_to_concepts.csv``; anything else (also unmapped labels) is not live hard coral, as in the paper.
Every annotated point gets an outcome: TP (both live hard coral), FP (model only), FN (annotation only), TN.

``export_source`` runs the model once and writes ``outputs/review/<source_id>/``:

- ``images/<image_id>.jpg``: the image (longest side at most ``JPEG_MAX_SIDE`` px; point coordinates stay in the
  original pixel grid, the widget scales the image to it);
- ``maps/<image_id>_<map>.png``: 8-bit maps at the model resolution: ``call`` (the paper's live hard coral call, 0 / 1),
  ``live_hard`` = P(scleractinia) x P(live), ``hard`` = P(scleractinia), ``live`` = P(live);
- ``points/<image_id>.json``: one entry per annotated point (position, label, annotation, model call, probabilities);
- ``manifest.json``: per-image summary (cover from the annotations, the model at the points and over all pixels,
  outcome counts).

So reviewing needs no GPU. The reviewer's input is stored next to the other outputs:

- ``outputs/source_review_points.csv``: per-point verdicts, append-only (latest row per point wins, empty clears):
  ``model_wrong`` (the annotation is right), ``annotation_wrong`` (the model is right), ``ambiguous``;
- ``outputs/source_review_images.csv``: one row per image (tag, note);
- ``outputs/source_review.csv``: one row per source (category, reason, and the verdict / tag counts at saving).
"""

from __future__ import annotations

import csv
import json
import sys
import threading
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from paper_style import HERE, OUT

REPO = HERE.parents[1]
sys.path[:0] = [str(HERE)]

CKPT_DIR = Path("/data/vision/beery/scratch/sauder/mermaid-segmentation/nbs/model_checkpoints/cbm_final_resmixed")
CHECKPOINT = CKPT_DIR / "model_step50000"
RESOLUTION = 768
N_IMAGES = 50
SEED = 0
LIVE_THRESHOLD = 0.5
JPEG_MAX_SIDE = 2048

EXPORT = OUT / "review"
POINT_REVIEWS = OUT / "source_review_points.csv"
IMAGE_NOTES = OUT / "source_review_images.csv"
SOURCE_NOTES = OUT / "source_review.csv"

MAPS = {  # name -> label shown in the widget
    "call": "model call (argmax scleractinia and P(live) > 0.5)",
    "live_hard": "P(scleractinia) × P(live)",
    "hard": "P(scleractinia)",
    "live": "P(live)",
}
BANDS = ((0.25, 0.5, 0.12), (0.5, 0.75, 0.3), (0.75, 1.0, 0.45))  # (low, high, opacity) of the probability shading
VERDICTS = ("model_wrong", "annotation_wrong", "ambiguous")
IMAGE_TAGS = ["–", "model error", "annotation error", "both", "ambiguous", "image unusable"]
CATEGORIES = [
    "",
    "Model: misses live coral",
    "Model: dead coral / turf / other predicted as live coral",
    "Model: fire coral or octocoral predicted as hard coral",
    "Annotation: wrong or inconsistent labels",
    "Annotation: label convention (bleached / dead / generic labels)",
    "Source: annotated area differs from the full image",
    "Source: image quality (dark, blurry, turbid, far away)",
    "Mixed",
    "Other",
]


# --- model and export (GPU) -----------------------------------------------------------------------------------------

def load_context(sources: list[int]):
    """Model and the CoralNet test images of ``sources`` (the dataset manifest read takes a minute or two)."""
    import qualitative_overlays as qo
    from predict import _stub_missing_pickled_modules

    _stub_missing_pickled_modules()
    return qo.load_context(
        "cbm_final_resmixed", sources, split="test", resolution=RESOLUTION, target="live_hard",
        data_config=REPO / "configs/data_config.yaml", checkpoint=CHECKPOINT,
        concept_id2name=CKPT_DIR / "concept_id2name.json", class_to_concepts=REPO / "configs/class_to_concepts.csv",
        model_config=REPO / "configs/model_config_cbm_dpt_lora_vitl.yaml")


def sample_images(ctx, source_id: int, n: int = N_IMAGES, seed: int = SEED) -> pd.DataFrame:
    """Up to ``n`` random images of the source that have annotated points."""
    counts = ctx.base.df_annotations.groupby("image_id").size().rename("n_points")
    imgs = ctx.base.df_images.join(counts, on="image_id")
    imgs = imgs[(imgs.source_id == source_id) & (imgs.n_points > 0)]
    return imgs.sample(n=min(n, len(imgs)), random_state=seed).reset_index(drop=True)


def read_image(ctx, meta) -> np.ndarray:
    image = np.asarray(ctx.base.read_image(**dict(meta)))
    return np.stack([image] * 3, axis=-1) if image.ndim == 2 else image


@torch.no_grad()
def predict(ctx, meta, image: np.ndarray | None = None) -> dict:
    """Maps (model resolution, see ``MAPS``) and the per-point table of one image."""
    meta = dict(meta)
    image = read_image(ctx, meta) if image is None else image
    h, w = image.shape[:2]
    _, concept_probs = ctx.predictor.forward_probs(ctx.predictor.preprocess(image)[None])
    probs = concept_probs[0]
    p_scl, p_live = probs[ctx.hard_channel], probs[ctx.live_channel]
    call = (probs[ctx.order_idx].argmax(dim=0) == ctx.hard_in_order) & (p_live > LIVE_THRESHOLD)
    maps = {"call": call.float(), "live_hard": p_scl * p_live, "hard": p_scl, "live": p_live}

    ann = ctx.base.df_annotations
    pts = ann[ann.image_id == meta["image_id"]][["row", "col", "coralnet_name", "source_label_name"]]
    pts = pts[(pts.row >= 0) & (pts.row < h) & (pts.col >= 0) & (pts.col < w)].reset_index(drop=True)
    at = ctx.predictor.sample_at_points(probs, pts.row.to_numpy(), pts.col.to_numpy(), h, w)
    order_names = [ctx.concept_names[i].removeprefix("order__") for i in ctx.order_idx]
    pred_order = at[ctx.order_idx].argmax(dim=0).cpu().numpy()
    rows = [ctx.concept_lookup.row(n) for n in pts.source_label_name]
    hard_code = np.array([int(r[ctx.hard_channel]) for r in rows])
    live_code = np.array([int(r[ctx.live_channel]) for r in rows])
    p_s, p_l = at[ctx.hard_channel].cpu().numpy(), at[ctx.live_channel].cpu().numpy()
    gt = (hard_code == 2) & (live_code == 2)
    pred = (pred_order == ctx.hard_in_order) & (p_l > LIVE_THRESHOLD)
    pts = pts.assign(hard_code=hard_code, live_code=live_code, pred_order=[order_names[i] for i in pred_order],
                     p_scleractinia=p_s, p_live=p_l, gt=gt, pred=pred,
                     outcome=np.select([gt & pred, gt & ~pred, ~gt & pred], ["TP", "FN", "FP"], "TN"))
    n = max(len(pts), 1)
    summary = {"source_id": int(meta["source_id"]), "image_id": int(meta["image_id"]), "H": h, "W": w,
               "n_points": len(pts), "truth": float(gt.sum() / n), "model_points": float(pred.sum() / n),
               "model": float(call.float().mean().item()),
               **{k: int((pts.outcome == k).sum()) for k in ("TP", "FP", "FN", "TN")}}
    return {"image": image, "maps": {k: v.cpu().numpy() for k, v in maps.items()}, "points": pts,
            "summary": summary}


def _write_image(pred: dict, folder: Path) -> dict:
    iid = pred["summary"]["image_id"]
    im = Image.fromarray(pred["image"])
    im.thumbnail((JPEG_MAX_SIDE, JPEG_MAX_SIDE))
    im.save(folder / "images" / f"{iid}.jpg", quality=88)
    for name, m in pred["maps"].items():
        Image.fromarray(np.clip(np.rint(m * 255), 0, 255).astype(np.uint8), mode="L").save(
            folder / "maps" / f"{iid}_{name}.png", optimize=True)
    pts = pred["points"]
    (folder / "points" / f"{iid}.json").write_text(json.dumps([{
        "idx": int(i), "row": int(r.row), "col": int(r.col), "label": str(r.coralnet_name),
        "gt": bool(r.gt), "hard_code": int(r.hard_code), "live_code": int(r.live_code),
        "pred": bool(r.pred), "outcome": str(r.outcome), "pred_order": str(r.pred_order),
        "p_scl": round(float(r.p_scleractinia), 3), "p_live": round(float(r.p_live), 3),
    } for i, r in enumerate(pts.itertuples())]))
    return pred["summary"]


def export_source(ctx, source_id: int, n: int = N_IMAGES, seed: int = SEED, refresh: bool = False) -> Path:
    """Predict the source's sample and write ``outputs/review/<source_id>/`` (skipped if it exists, unless
    ``refresh``)."""
    folder = EXPORT / str(source_id)
    if (folder / "manifest.json").exists() and not refresh:
        man = json.loads((folder / "manifest.json").read_text())
        if man.get("n") == n and man.get("seed") == seed:
            return folder
    for sub in ("images", "maps", "points"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    images = []
    for _, meta in sample_images(ctx, source_id, n, seed).iterrows():
        try:
            images.append(_write_image(predict(ctx, meta), folder))
        except Exception as e:  # noqa: BLE001  (unreadable image: skip, keep going)
            print(f"skip source {source_id} image {meta.image_id}: {e}")
    man = {"source_id": source_id, "n": n, "seed": seed, "resolution": RESOLUTION, "checkpoint": str(CHECKPOINT),
           "created": datetime.now().isoformat(" ", "seconds"), "images": images}
    (folder / "manifest.json").write_text(json.dumps(man, indent=1))
    return folder


# --- reading the export (no GPU) ------------------------------------------------------------------------------------

def manifest(source_id: int) -> dict:
    return json.loads((EXPORT / str(source_id) / "manifest.json").read_text())


def points(source_id: int) -> pd.DataFrame:
    """All points of the source's exported sample, with ``image_id``."""
    man = manifest(source_id)
    return pd.concat([pd.DataFrame(json.loads((EXPORT / str(source_id) / "points" / f"{m['image_id']}.json")
                                               .read_text())).assign(image_id=m["image_id"])
                      for m in man["images"]], ignore_index=True)


def source_summary(source_id: int) -> dict:
    """Cover on the sample (%) and FP / FN share of the points."""
    im, pts = pd.DataFrame(manifest(source_id)["images"]), points(source_id)
    return {"images": len(im), "points": len(pts), "truth_pct": round(100 * im.truth.mean(), 1),
            "model_points_pct": round(100 * im.model_points.mean(), 1),
            "model_all_pixels_pct": round(100 * im.model.mean(), 1),
            "FP_pct": round(100 * (pts.outcome == "FP").mean(), 1),
            "FN_pct": round(100 * (pts.outcome == "FN").mean(), 1)}


CODE_NAMES = {0: "not given", 1: "no", 2: "yes"}  # concept codes of configs/class_to_concepts.csv rows


def error_labels(source_id: int, k: int = 6) -> list[dict]:
    """Most common labels of the FP and FN points in the sample, with the order the model predicts."""
    pts = points(source_id)
    rows = []
    for outcome in ("FP", "FN"):
        d = pts[pts.outcome == outcome]
        for label, g in d.groupby("label"):
            rows.append({"outcome": outcome, "label": label, "points": len(g), "images": int(g.image_id.nunique()),
                         "gt_scleractinia": CODE_NAMES[int(g.hard_code.mode()[0])],
                         "gt_live": CODE_NAMES[int(g.live_code.mode()[0])],
                         "predicted_order": g.pred_order.value_counts().index[0],
                         "mean_p_live": round(float(g.p_live.mean()), 2)})
    df = pd.DataFrame(rows, columns=["outcome", "label", "points", "images", "gt_scleractinia", "gt_live",
                                     "predicted_order", "mean_p_live"])
    df = df.sort_values(["outcome", "points"], ascending=[False, False]).groupby("outcome").head(k)
    return df.to_dict("records")


def review_sources(include_flagged: bool = False) -> pd.DataFrame:
    """Sources to review: ``outputs/large_error_sources.csv`` (|bias| > 5 pp), optionally plus
    ``outputs/flagged_sources.csv``. Columns: source_id, name, region, images, bias_pp, category, likely_reason."""
    cols = ["source_id", "name", "region", "images", "bias_pp", "category", "likely_reason"]
    df = pd.read_csv(OUT / "large_error_sources.csv")[cols]
    if include_flagged:
        fl = pd.read_csv(OUT / "flagged_sources.csv").assign(category="Flagged: unmapped coral labels")
        fl["likely_reason"] = "Unmapped labels: " + fl.unmapped_labels.astype(str)
        df = pd.concat([df, fl[cols]], ignore_index=True)
    return df.reset_index(drop=True)


# --- reviewer input -------------------------------------------------------------------------------------------------

_LOCK = threading.Lock()
POINT_FIELDS = ["time", "source_id", "image_id", "idx", "row", "col", "label", "gt", "pred", "outcome", "verdict"]


def point_reviews() -> pd.DataFrame:
    """Latest verdict per point (cleared ones dropped)."""
    if not POINT_REVIEWS.exists():
        return pd.DataFrame(columns=POINT_FIELDS)
    df = pd.read_csv(POINT_REVIEWS, keep_default_na=False).drop_duplicates(["image_id", "idx"], keep="last")
    return df[df.verdict != ""].reset_index(drop=True)


def save_point_review(body: dict) -> None:
    """Append one point verdict (``""`` clears)."""
    if body.get("verdict", "") not in (*VERDICTS, ""):
        raise ValueError(f"unknown verdict {body.get('verdict')!r}")
    row = {k: body.get(k, "") for k in POINT_FIELDS} | {"time": datetime.now().isoformat(" ", "seconds")}
    with _LOCK:
        new = not POINT_REVIEWS.exists()
        with POINT_REVIEWS.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=POINT_FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)


def _read(path: Path, key: list[str]) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False) if path.exists() else pd.DataFrame(columns=key)


def _upsert(path: Path, key: list[str], row: dict) -> None:
    with _LOCK:
        df = _read(path, key)
        if len(df):
            same = np.logical_and.reduce([df[k].astype(str) == str(row[k]) for k in key])
            df = df[~same]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).sort_values(key)
        df.to_csv(path, index=False)


def image_notes(source_id: int | None = None) -> pd.DataFrame:
    df = _read(IMAGE_NOTES, ["source_id", "image_id", "tag", "note", "updated"])
    return df if source_id is None else df[df.source_id.astype(str) == str(source_id)]


def save_image_note(source_id: int, image_id: int, tag: str, note: str) -> None:
    _upsert(IMAGE_NOTES, ["source_id", "image_id"], {"source_id": source_id, "image_id": image_id, "tag": tag,
                                                     "note": note, "updated": datetime.now().isoformat(" ", "seconds")})


def source_notes() -> pd.DataFrame:
    return _read(SOURCE_NOTES, ["source_id", "category", "reason", "verdicts", "image_tags", "updated"])


def save_source_note(source_id: int, category: str, reason: str) -> None:
    pr = point_reviews()
    pr = pr[pr.source_id.astype(str) == str(source_id)]
    tags = image_notes(source_id)
    tags = tags[~tags.tag.astype(str).isin(["", IMAGE_TAGS[0]])]
    _upsert(SOURCE_NOTES, ["source_id"], {
        "source_id": source_id, "category": category, "reason": reason,
        "verdicts": "; ".join(f"{o} {v} {n}" for (o, v), n in pr.groupby(["outcome", "verdict"]).size().items()),
        "image_tags": "; ".join(f"{t} {n}" for t, n in tags.tag.value_counts().items()),
        "updated": datetime.now().isoformat(" ", "seconds")})


def corrected_cover(source_id: int) -> dict:
    """Annotation cover on the sample before and after the point verdicts: an FN judged ``annotation_wrong`` is not
    live hard coral, an FP judged ``annotation_wrong`` is. In %."""
    pts = points(source_id)
    pr = point_reviews()
    pr = pr[pr.source_id.astype(str) == str(source_id)]
    wrong = {f"{r.image_id}:{r.idx}" for r in pr.itertuples() if r.verdict == "annotation_wrong"}
    flip = (pts.image_id.astype(str) + ":" + pts.idx.astype(str)).isin(wrong)
    gt = pts["gt"].astype(bool) ^ flip
    per_image = lambda s: 100 * s.groupby(pts.image_id).mean().mean()
    return {"truth_pct": round(per_image(pts["gt"]), 1), "corrected_truth_pct": round(per_image(gt), 1),
            "model_points_pct": round(per_image(pts["pred"]), 1), "flipped_points": int(flip.sum())}


def verdict_tally() -> dict:
    """Point verdicts over all sources: ``{"FP": {verdict: n}, "FN": {...}}``."""
    pr = point_reviews()
    return {o: {v: int(((pr.outcome == o) & (pr.verdict == v)).sum()) for v in VERDICTS} for o in ("FP", "FN")}
