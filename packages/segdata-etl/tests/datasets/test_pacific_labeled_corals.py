"""``segdata build pacific_labeled_corals`` and its long-form annotation helpers."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest
from s3_fake import FakeS3

from segdata_etl.common.release import INGEST_BUCKET
from segdata_etl.datasets import pacific_labeled_corals

from .conftest import ingest_manifest_bytes, jpeg, stage_build

PREFIX = "external_validation_datasets/pacific_labeled_corals/"
CLASSES = {"unlabeled": 0, "Acropora": 2, "Bare substrate": 5, "Pocillopora": 7}
ANNOTATORS = ["archived", "host", *(f"visitor{i}" for i in range(1, 6))]
# (site, subset, image_id, ext) -> bytes
IMAGES = {
    ("heron_reef", "reference", "ref_1", ".JPG"): jpeg(7, 5),
    ("heron_reef", "evaluation", "ev_1", ".jpg"): jpeg(6, 4),
    ("nanwan_bay", "reference", "nb_1", ".jpg"): jpeg(5, 3),
}
NA = None
# site, subset, raw_imageid, image_id, image_ext, row, col, archived, host, visitor1..visitor5
Annotation = tuple[object, ...]
REF_1: Annotation = ("heron_reef", "reference", 11, "ref_1", ".JPG", 1, 2, "Acropora", *[NA] * 6)
EV_1: Annotation = (
    *("heron_reef", "evaluation", 4, "ev_1", ".jpg", 0, 3),
    *("Acropora", "Pocillopora", "Acropora", NA, NA, NA, NA),
)
NB_1: Annotation = (
    *("nanwan_bay", "reference", 9, "nb_1", ".jpg", 2, 4),
    *("Bare substrate", *[NA] * 6),
)
ANNOTATIONS = [REF_1, EV_1, NB_1]


def _frame(rows: list[Annotation]) -> pd.DataFrame:
    columns = ["site", "subset", "raw_imageid", "image_id", "image_ext", "row", "col", *ANNOTATORS]
    return pd.DataFrame(rows, columns=columns).astype(
        {"raw_imageid": "int64", **dict.fromkeys(ANNOTATORS, "string")}
    )


def _ingested(s3: FakeS3) -> None:
    buf = io.BytesIO()
    _frame(ANNOTATIONS).to_parquet(buf, index=False)
    files = {
        "manifest.json": ingest_manifest_bytes("pacific_labeled_corals"),
        "classes.json": json.dumps(CLASSES).encode(),
        "pacific_labeled_corals_annotations.parquet": buf.getvalue(),
    }
    for (site, subset, image_id, ext), data in IMAGES.items():
        files[f"images/{site}/{subset}/{image_id}{ext}"] = data
    for name, data in files.items():
        s3.put(INGEST_BUCKET, PREFIX + name, data)


def test_long_annotations_gives_one_row_per_annotator_label_in_position_order() -> None:
    long = pacific_labeled_corals._long_annotations(_frame(ANNOTATIONS))

    assert long.to_dict("records") == [
        {"image_id": "ref_1", "row": 1, "col": 2, "annotator": "archived", "source_label_name": "Acropora"},
        {"image_id": "ev_1", "row": 0, "col": 3, "annotator": "archived", "source_label_name": "Acropora"},
        {"image_id": "ev_1", "row": 0, "col": 3, "annotator": "host", "source_label_name": "Pocillopora"},
        {"image_id": "ev_1", "row": 0, "col": 3, "annotator": "visitor1", "source_label_name": "Acropora"},
        {"image_id": "nb_1", "row": 2, "col": 4, "annotator": "archived", "source_label_name": "Bare substrate"},
    ]  # fmt: skip


def test_require_unique_positions_refuses_a_position_on_two_rows() -> None:
    pacific_labeled_corals._require_unique_positions(_frame(ANNOTATIONS))
    duplicate = (*REF_1[:7], "Pocillopora", *[NA] * 6)

    with pytest.raises(ValueError, match=r"1 duplicated positions.*\('ref_1', 1, 2\)"):
        pacific_labeled_corals._require_unique_positions(_frame([*ANNOTATIONS, duplicate]))


def test_image_attrs_gives_each_image_its_subset_and_raw_imageid() -> None:
    assert pacific_labeled_corals._image_attrs(_frame(ANNOTATIONS)) == {
        "ref_1": {"subset": "reference", "raw_imageid": 11},
        "ev_1": {"subset": "evaluation", "raw_imageid": 4},
        "nb_1": {"subset": "reference", "raw_imageid": 9},
    }


def test_build_stages_a_pacific_version_with_long_points_and_image_attrs(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _ingested(s3)

    staged = stage_build(pacific_labeled_corals.DATASET, s3, repo, tmp_path)

    assert staged.images.select(["image_id", "key", "group", "attrs"]).to_pylist() == [
        {"image_id": "ev_1", "key": "heron_reef/ev_1.jpg", "group": "heron_reef",
         "attrs": '{"raw_imageid": 4, "subset": "evaluation"}'},
        {"image_id": "ref_1", "key": "heron_reef/ref_1.jpg", "group": "heron_reef",
         "attrs": '{"raw_imageid": 11, "subset": "reference"}'},
        {"image_id": "nb_1", "key": "nanwan_bay/nb_1.jpg", "group": "nanwan_bay",
         "attrs": '{"raw_imageid": 9, "subset": "reference"}'},
    ]  # fmt: skip
    assert staged.points is not None
    assert staged.points.select(["image_id", "label_id", "annotator"]).to_pylist() == [
        {"image_id": "ref_1", "label_id": 2, "annotator": "archived"},
        {"image_id": "ev_1", "label_id": 2, "annotator": "archived"},
        {"image_id": "ev_1", "label_id": 7, "annotator": "host"},
        {"image_id": "ev_1", "label_id": 2, "annotator": "visitor1"},
        {"image_id": "nb_1", "label_id": 5, "annotator": "archived"},
    ]
    assert [copy["src_key"] for copy in staged.copies] == [
        f"{PREFIX}images/heron_reef/evaluation/ev_1.jpg",
        f"{PREFIX}images/nanwan_bay/reference/nb_1.jpg",
        f"{PREFIX}images/heron_reef/reference/ref_1.JPG",
    ]
    assert staged.manifest.source.license == "CC0 1.0 (Dryad)"
