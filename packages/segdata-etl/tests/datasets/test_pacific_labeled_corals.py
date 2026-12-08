"""The Pacific prepare node, on an in-memory ingested prefix."""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pytest

from segdata_etl.datasets.external import IngestedImage
from segdata_etl.datasets.pacific_labeled_corals import build_points_and_images

from .conftest import ingested_dataset

CLASSES = {"unlabeled": 0, "Acropora": 2, "Bare substrate": 5, "Pocillopora": 7}
LABELS = pa.table({"label_id": [2, 5, 7]})
ANNOTATORS = ["archived", "host", *(f"visitor{i}" for i in range(1, 6))]
KEYS = [
    "images/heron_reef/reference/ref_1.JPG",
    "images/heron_reef/evaluation/ev_1.jpg",
    "images/nanwan_bay/reference/nb_1.jpg",
    "classes.json",
]
NA = None
# site, subset, raw_imageid, image_id, row, col, archived, host, visitor1..visitor5
ANNOTATIONS: list[tuple[object, ...]] = [
    ("heron_reef", "reference", 11, "ref_1", 1, 2, "Acropora", NA, NA, NA, NA, NA, NA),
    ("heron_reef", "evaluation", 4, "ev_1", 0, 3, "Acropora", "Pocillopora", "Acropora")
    + (NA,) * 4,
    ("nanwan_bay", "reference", 9, "nb_1", 2, 4, "Bare substrate", NA, NA, NA, NA, NA, NA),
]


def _prepare(annotations: list[tuple[object, ...]]) -> tuple[pa.Table, list[IngestedImage]]:
    columns = ["site", "subset", "raw_imageid", "image_id", "row", "col", *ANNOTATORS]
    frame = pd.DataFrame(annotations, columns=columns).astype(
        {"raw_imageid": "int64", **dict.fromkeys(ANNOTATORS, "string")}
    )
    ingested = ingested_dataset("pacific_labeled_corals", frame, CLASSES, KEYS)
    return build_points_and_images(ingested, LABELS)


def test_points_hold_one_row_per_present_annotator_in_annotator_order() -> None:
    points, _ = _prepare(ANNOTATIONS)

    assert points.to_pylist() == [
        {"image_id": "ref_1", "row": 1, "col": 2, "label_id": 2, "annotator": "archived"},
        {"image_id": "ev_1", "row": 0, "col": 3, "label_id": 2, "annotator": "archived"},
        {"image_id": "ev_1", "row": 0, "col": 3, "label_id": 7, "annotator": "host"},
        {"image_id": "ev_1", "row": 0, "col": 3, "label_id": 2, "annotator": "visitor1"},
        {"image_id": "nb_1", "row": 2, "col": 4, "label_id": 5, "annotator": "archived"},
    ]


def test_images_are_grouped_by_site_with_subset_and_raw_imageid_attrs() -> None:
    _, images = _prepare(ANNOTATIONS)

    assert sorted(images, key=lambda image: image.image_id) == [
        IngestedImage(
            "ev_1",
            "heron_reef",
            KEYS[1],
            f"e-{KEYS[1]}",
            attrs={"subset": "evaluation", "raw_imageid": 4},
        ),
        IngestedImage(
            "nb_1",
            "nanwan_bay",
            KEYS[2],
            f"e-{KEYS[2]}",
            attrs={"subset": "reference", "raw_imageid": 9},
        ),
        IngestedImage(
            "ref_1",
            "heron_reef",
            KEYS[0],
            f"e-{KEYS[0]}",
            attrs={"subset": "reference", "raw_imageid": 11},
        ),
    ]


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (("heron_reef", "reference", 11, "ref_1", 1, 2), "duplicated positions"),
        (("heron_reef", "reference", 12, "ref_1", 3, 3), "raw_imageid"),
    ],
    ids=["duplicated-position", "two-raw-imageids"],
)
def test_inconsistent_annotations_are_refused(extra: tuple[object, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _prepare([*ANNOTATIONS, (*extra, "Acropora", *(NA,) * 6)])
