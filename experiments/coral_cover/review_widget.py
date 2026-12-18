"""Notebook widget for the source review (``Source_Review.ipynb``): runs in a Jupyter / VS Code notebook output, no
server or port. Combines the earlier point review page (chat 15: canvas with zoom / pan, probability bands, a verdict
per point by key) with the per-source review (sample summary, automatic diagnosis, image tags, a reason per source).

Reads what ``source_review.export_source`` wrote (``outputs/review/<source_id>/``), so it needs no GPU. Every verdict
and note is saved by the kernel at once (``source_review.save_point_review`` / ``save_image_note`` /
``save_source_note``).

    from review_widget import SourceReview
    w = SourceReview(sr.review_sources())   # click into the widget once, then use the keys

Requires ``anywidget``.
"""

from __future__ import annotations

import base64
from pathlib import Path

import anywidget
import pandas as pd
import traitlets

import source_review as sr

HERE = Path(__file__).resolve().parent


def _data_url(path: Path, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode()


class SourceReview(anywidget.AnyWidget):
    _esm = HERE / "review_widget.js"
    _css = HERE / "review_widget.css"

    sources = traitlets.List().tag(sync=True)
    reviews = traitlets.Dict().tag(sync=True)
    image_notes = traitlets.Dict().tag(sync=True)
    categories = traitlets.List().tag(sync=True)
    image_tags = traitlets.List().tag(sync=True)
    maps = traitlets.Dict().tag(sync=True)
    bands = traitlets.List().tag(sync=True)
    height = traitlets.Int(860).tag(sync=True)

    def __init__(self, sources: pd.DataFrame, height: int = 860, **kwargs):
        notes = sr.source_notes().set_index(sr.source_notes().source_id.astype(str))
        rows = []
        for r in sources.to_dict("records"):
            sid = int(r["source_id"])
            if not (sr.EXPORT / str(sid) / "manifest.json").exists():
                print(f"source {sid}: not exported yet (source_review.export_source), skipped")
                continue
            note = notes.loc[str(sid)].to_dict() if str(sid) in notes.index else {}
            rows.append({**{k: (v if pd.notna(v) else "") for k, v in r.items()}, "source_id": sid,
                         "summary": sr.source_summary(sid), "error_labels": sr.error_labels(sid),
                         "note": {k: str(note.get(k, "")) for k in ("category", "reason", "updated")}})
        pr = sr.point_reviews()
        inotes = sr.image_notes()
        super().__init__(
            sources=rows, height=height, categories=sr.CATEGORIES, image_tags=sr.IMAGE_TAGS, maps=sr.MAPS,
            bands=[list(b) for b in sr.BANDS],
            reviews={f"{r.image_id}:{r.idx}": r.verdict for r in pr.itertuples()},
            image_notes={str(r.image_id): {"tag": str(r.tag), "note": str(r.note)} for r in inotes.itertuples()},
            **kwargs)
        self.on_msg(self._on_msg)

    def _on_msg(self, _widget, content: dict, _buffers) -> None:
        req, kind = content.get("req"), content.get("type")
        try:
            if kind == "source":
                sid = int(content["source_id"])
                man = sr.manifest(sid)
                pts = sr.points(sid)
                reply = {"images": man["images"], "corrected": sr.corrected_cover(sid), "tally_all": sr.verdict_tally(),
                         "points": {str(i): g.drop(columns="image_id").to_dict("records")
                                    for i, g in pts.groupby(pts.image_id.astype(str))}}
            elif kind == "load":
                folder, iid = sr.EXPORT / str(int(content["source_id"])), str(content["image_id"])
                reply = {"image": _data_url(folder / "images" / f"{iid}.jpg", "image/jpeg"),
                         "maps": {k: _data_url(folder / "maps" / f"{iid}_{k}.png", "image/png") for k in sr.MAPS}}
            elif kind == "verdict":
                body = content["body"]
                sr.save_point_review(body)
                key, reviews = f"{body['image_id']}:{body['idx']}", dict(self.reviews)
                if body.get("verdict"):
                    reviews[key] = body["verdict"]
                else:
                    reviews.pop(key, None)
                self.reviews = reviews
                reply = {"corrected": sr.corrected_cover(int(body["source_id"])), "tally_all": sr.verdict_tally()}
            elif kind == "image_note":
                sr.save_image_note(int(content["source_id"]), int(content["image_id"]), content["tag"],
                                   content.get("note", ""))
                reply = {}
            elif kind == "source_note":
                sr.save_source_note(int(content["source_id"]), content["category"], content.get("reason", ""))
                reply = {}
            else:
                raise ValueError(f"unknown message {kind!r}")
            self.send({"req": req, "ok": True, **reply})
        except Exception as e:  # noqa: BLE001  (report to the page instead of failing silently)
            self.send({"req": req, "ok": False, "error": f"{type(e).__name__}: {e}"})
