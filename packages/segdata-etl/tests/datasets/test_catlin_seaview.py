"""``segdata pool ingest catlin_seaview`` from a fake ingest prefix into a local stage."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import pytest
from s3_fake import FakeS3

from segdata_etl.datasets import catlin_seaview
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState

from .conftest import (
    CLEAN_GIT,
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

PREFIX = "external_validation_datasets/catlin_seaview/"
# (region, image_id) -> (width, height)
IMAGE_SIZES = {("ATL", "1001"): (7, 5), ("ATL", "1002"): (6, 4), ("PAC_USA", "2001"): (5, 3)}
CLASSES = {"unlabeled": 0, "Acropora digitate": 5, "Loose Substrate: Sand": 9, "Water": 12}
ANNOTATIONS = [
    ("ATL", "1001", 1, 2, "Acropora digitate"),
    ("ATL", "1001", 3, 4, "Loose Substrate: Sand"),
    ("ATL", "1002", 0, 0, "Acropora digitate"),
    ("PAC_USA", "2001", 2, 1, "Water"),
]


def _parquet(rows: list[tuple[str, str, int, int, str]]) -> bytes:
    columns = ["region", "image_id", "row", "col", "source_label_name"]
    buf = io.BytesIO()
    pd.DataFrame(rows, columns=columns).to_parquet(buf, index=False)
    return buf.getvalue()


def _images() -> dict[tuple[str, str], bytes]:
    return {pair: jpeg(*size) for pair, size in IMAGE_SIZES.items()}


def _ingested(
    s3: FakeS3,
    annotations: list[tuple[str, str, int, int, str]] = ANNOTATIONS,
    images: dict[tuple[str, str], bytes] | None = None,
) -> None:
    """Write a Catlin-shaped ingest prefix into ``s3``; ``images`` replaces the image bytes."""
    files = {
        "manifest.json": ingest_manifest_bytes("catlin_seaview", {"damaged_images": 2}),
        "classes.json": json.dumps(CLASSES).encode(),
        "catlin_seaview_annotations.parquet": _parquet(annotations),
    }
    for (region, image_id), data in (images or _images()).items():
        files[f"images/{region}/{image_id}.jpg"] = data
    for name, data in files.items():
        s3.put(INGEST_BUCKET, PREFIX + name, data)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


@pytest.fixture
def staged(repo: Path, tmp_path: Path) -> Staged:
    s3 = FakeS3()
    _ingested(s3)
    return stage_pool(catlin_seaview.DATASET, s3, repo, tmp_path)


def test_ingest_writes_image_rows_from_the_ingested_objects(staged: Staged) -> None:
    def row(region: str, image_id: str) -> dict[str, object]:
        width, height = IMAGE_SIZES[(region, image_id)]
        data = jpeg(width, height)
        return {
            "image_id": image_id,
            "key": f"{region}/{image_id}.jpg",
            **probed_columns(data),
            "media_type": "image/jpeg",
            "width": width,
            "height": height,
            "group": region,
            **no_mask(),
            "source_fingerprint": ingested_etag(data),
            "source_name": f"{image_id}.jpg",
            "attrs": None,
        }

    assert sorted(staged.rows("images"), key=lambda r: r["image_id"]) == [
        row("ATL", "1001"),
        row("ATL", "1002"),
        row("PAC_USA", "2001"),
    ]


def test_ingest_writes_the_points_of_each_region_in_its_part(staged: Staged) -> None:
    points = {group: part.points for group, part in staged.parts.items()}
    assert {group: t.to_pylist() for group, t in points.items() if t is not None} == {
        "ATL": [
            {"image_id": "1001", "row": 1, "col": 2, "label_id": 5, "annotator": "default"},
            {"image_id": "1001", "row": 3, "col": 4, "label_id": 9, "annotator": "default"},
            {"image_id": "1002", "row": 0, "col": 0, "label_id": 5, "annotator": "default"},
        ],
        "PAC_USA": [
            {"image_id": "2001", "row": 2, "col": 1, "label_id": 12, "annotator": "default"},
        ],
    }


@pytest.mark.parametrize(
    "git",
    [
        GitState(sha=CLEAN_GIT.sha, dirty=True, pushed=True),
    ],
    ids=["dirty"],
)
def test_ingest_refuses_an_unpublishable_tree_before_reading_s3(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git: GitState
) -> None:
    s3 = FakeS3()
    _ingested(s3)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: git)
    stage = tmp_path / "stage"

    with pytest.raises(PublishRefused):
        catlin_seaview.run(ingest_args(catlin_seaview.DATASET, stage, "0" * 64), s3)

    assert s3.calls == []
    assert not stage.exists()


@pytest.mark.parametrize(
    ("annotations", "message"),
    [
        ([*ANNOTATIONS, ("ATL", "1002", 1, 1, "Not a class")], "Not a class"),
        ([*ANNOTATIONS, ("ATL", "1003", 1, 1, "Water")], "1003"),
    ],
    ids=["label-not-in-classes", "image-object-missing"],
)
def test_ingest_refuses_inconsistent_annotations_before_staging(
    repo: Path,
    tmp_path: Path,
    annotations: list[tuple[str, str, int, int, str]],
    message: str,
) -> None:
    s3 = FakeS3()
    _ingested(s3, annotations)
    stage = tmp_path / "stage"
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)

    with pytest.raises(ValueError, match=message):
        catlin_seaview.run(ingest_args(catlin_seaview.DATASET, stage, taxonomy_sha), s3)

    assert not stage.exists()
