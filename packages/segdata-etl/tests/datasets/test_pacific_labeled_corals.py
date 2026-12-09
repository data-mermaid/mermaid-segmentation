"""``segdata pool ingest pacific_labeled_corals`` from a fake ingest prefix into a local stage."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest
from s3_fake import FakeS3

from segdata_etl.datasets import pacific_labeled_corals

from .conftest import (
    INGEST_BUCKET,
    Staged,
    ingest_args,
    ingest_manifest_bytes,
    ingested_etag,
    jpeg,
    make_repo,
    no_mask,
    probed_columns,
    publish_fixture_taxonomy,
    stage_pool,
)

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
ANNOTATIONS: list[Annotation] = [
    ("heron_reef", "reference", 11, "ref_1", ".JPG", 1, 2, "Acropora", NA, NA, NA, NA, NA, NA),
    (
        "heron_reef",
        "evaluation",
        4,
        "ev_1",
        ".jpg",
        0,
        3,
        "Acropora",
        "Pocillopora",
        "Acropora",
        NA,
        NA,
        NA,
        NA,
    ),
    ("nanwan_bay", "reference", 9, "nb_1", ".jpg", 2, 4, "Bare substrate", NA, NA, NA, NA, NA, NA),
]


def _parquet(rows: list[Annotation]) -> bytes:
    columns = ["site", "subset", "raw_imageid", "image_id", "image_ext", "row", "col", *ANNOTATORS]
    frame = pd.DataFrame(rows, columns=columns).astype(
        {"raw_imageid": "int64", **dict.fromkeys(ANNOTATORS, "string")}
    )
    buf = io.BytesIO()
    frame.to_parquet(buf, index=False)
    return buf.getvalue()


def _ingested(s3: FakeS3, annotations: list[Annotation] = ANNOTATIONS) -> None:
    files = {
        "manifest.json": ingest_manifest_bytes("pacific_labeled_corals"),
        "classes.json": json.dumps(CLASSES).encode(),
        "pacific_labeled_corals_annotations.parquet": _parquet(annotations),
    }
    for (site, subset, image_id, ext), data in IMAGES.items():
        files[f"images/{site}/{subset}/{image_id}{ext}"] = data
    for name, data in files.items():
        s3.put(INGEST_BUCKET, PREFIX + name, data)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


@pytest.fixture
def staged(repo: Path, tmp_path: Path) -> Staged:
    s3 = FakeS3()
    _ingested(s3)
    return stage_pool(pacific_labeled_corals.DATASET, s3, repo, tmp_path)


def test_ingest_groups_images_by_site_with_subset_and_raw_imageid_in_attrs(
    staged: Staged,
) -> None:
    def row(site: str, subset: str, image_id: str, ext: str, w: int, h: int, raw: int) -> dict:
        data = IMAGES[(site, subset, image_id, ext)]
        return {
            "image_id": image_id,
            "key": f"{site}/{image_id}.jpg",
            **probed_columns(data),
            "media_type": "image/jpeg",
            "width": w,
            "height": h,
            "group": site,
            **no_mask(),
            "source_fingerprint": ingested_etag(data),
            "source_name": f"{image_id}{ext}",
            "attrs": f'{{"raw_imageid": {raw}, "subset": "{subset}"}}',
        }

    assert sorted(staged.rows("images"), key=lambda r: r["image_id"]) == [
        row("heron_reef", "evaluation", "ev_1", ".jpg", 6, 4, 4),
        row("nanwan_bay", "reference", "nb_1", ".jpg", 5, 3, 9),
        row("heron_reef", "reference", "ref_1", ".JPG", 7, 5, 11),
    ]


def test_ingest_writes_one_point_row_per_present_annotator(staged: Staged) -> None:
    assert staged.rows("points") == [
        {"image_id": "ref_1", "row": 1, "col": 2, "label_id": 2, "annotator": "archived"},
        {"image_id": "ev_1", "row": 0, "col": 3, "label_id": 2, "annotator": "archived"},
        {"image_id": "ev_1", "row": 0, "col": 3, "label_id": 7, "annotator": "host"},
        {"image_id": "ev_1", "row": 0, "col": 3, "label_id": 2, "annotator": "visitor1"},
        {"image_id": "nb_1", "row": 2, "col": 4, "label_id": 5, "annotator": "archived"},
    ]


@pytest.mark.parametrize(
    ("changed", "position", "message"),
    [
        (("heron_reef", "evaluation", 11, "ref_1"), (3, 3), "evaluation"),
        (("heron_reef", "reference", 12, "ref_1"), (3, 3), "raw_imageid"),
        (("heron_reef", "reference", 11, "ref_1"), (1, 2), "duplicated positions"),
    ],
    ids=["other-subset", "two-raw-imageids", "duplicated-position"],
)
def test_ingest_refuses_inconsistent_annotations_before_staging(
    repo: Path,
    tmp_path: Path,
    changed: tuple[str, str, int, str],
    position: tuple[int, int],
    message: str,
) -> None:
    s3 = FakeS3()
    extra = (*changed, ".JPG", *position, "Acropora", NA, NA, NA, NA, NA, NA)
    _ingested(s3, [*ANNOTATIONS, extra])
    stage = tmp_path / "stage"
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)

    with pytest.raises(ValueError, match=message):
        pacific_labeled_corals.run(
            ingest_args(pacific_labeled_corals.DATASET, stage, taxonomy_sha), s3
        )

    assert not stage.exists()


def test_ingest_drops_every_annotator_row_of_a_point_past_an_edge_and_counts_the_rows(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    # ref_1 is 7 wide, so col 7 is outside; both annotators' rows go.
    outside = ("heron_reef", "reference", 11, "ref_1", ".JPG", 1, 7, "Acropora", "Bare substrate")
    _ingested(s3, [*ANNOTATIONS, (*outside, NA, NA, NA, NA, NA)])

    staged = stage_pool(pacific_labeled_corals.DATASET, s3, repo, tmp_path)

    assert staged.parts["heron_reef"].ingest.stats.dropped == {
        "image_unreadable_header": 0,
        "points_out_of_bounds": 2,
    }
    points = staged.rows("points")
    assert len(points) == 5
    assert (1, 7) not in {(r["row"], r["col"]) for r in points}
