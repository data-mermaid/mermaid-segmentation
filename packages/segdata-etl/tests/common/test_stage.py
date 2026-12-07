from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pyarrow as pa
import pytest
from s3_fake import FakeS3

from segdata_etl.common import stage
from segdata_etl.common.stage import next_free_version, stage_version
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import GitState, Publishable
from segdata_spec.layout import dataset_prefix
from segdata_spec.manifest import ImageStore, SourceInfo
from segdata_spec.schema import DatasetTables

GIT = GitState(sha="abcdef1234567", dirty=False, pushed=True)
SOURCE = SourceInfo(type="test", uri="s3://src/", revision="r1")
STORE = ImageStore(bucket=DATASET_BUCKET, prefix="images/ds/", owner="segdata")


class _Clock(datetime):
    @classmethod
    def now(cls, tz=None):
        # A naive now() is host-local 23:30, the previous day in UTC; a UTC now() is the next day.
        return (
            datetime(2026, 11, 24, 4, 30, tzinfo=UTC)
            if tz is not None
            else datetime(2026, 11, 23, 23, 30)
        )


def _tables() -> DatasetTables:
    images = pa.table(
        {
            "image_id": ["a"],
            "key": ["a.jpg"],
            "etag": ["e"],
            "size": [1],
            "crc64nvme": pa.nulls(1, pa.string()),
            "media_type": ["image/jpeg"],
            "width": [8],
            "height": [8],
            "group": ["g"],
            "mask_key": pa.nulls(1, pa.string()),
            "mask_etag": pa.nulls(1, pa.string()),
            "mask_size": pa.nulls(1, pa.int64()),
            "mask_crc64nvme": pa.nulls(1, pa.string()),
            "source_fingerprint": ["fp"],
            "source_name": pa.nulls(1, pa.string()),
            "attrs": [json.dumps({})],
        }
    )
    points = pa.table(
        {
            "image_id": ["a"],
            "row": [1],
            "col": [1],
            "label_id": [1],
            "annotator": ["default"],
        }
    )
    labels = pa.table(
        {
            "label_id": [1],
            "name": ["x"],
            "mermaid_benthic_attribute_id": pa.nulls(1, pa.string()),
            "mermaid_benthic_attribute": pa.nulls(1, pa.string()),
            "mermaid_growth_form": pa.nulls(1, pa.string()),
            "mapping_source": ["identity"],
        }
    )
    counts = pa.table({"image_id": ["a"], "label_id": [1], "n": [1]})
    return DatasetTables(images=images, points=points, labels=labels, label_counts=counts)


def _stage(stage_dir: Path, repo_root: Path):
    return stage_version(
        stage_dir,
        repo=Publishable(git=GIT, uv_lock_sha256="0" * 64),
        client=FakeS3(),
        dataset="ds",
        kind="points",
        tables=_tables(),
        image_store=STORE,
        etl_command="segdata build ds",
        source=SOURCE,
        label_mapping=None,
        dropped=None,
        taxonomy=None,
        pool=None,
        ingests=(),
        labels_ingest=None,
        selection=None,
    )


@pytest.fixture
def repo_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_text("lock")
    return root


def test_stage_version_stages_names_and_prints(
    tmp_path: Path,
    repo_root: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    monkeypatch.setattr(stage, "datetime", _Clock)
    stage_dir = tmp_path / "stage"

    staged = _stage(stage_dir, repo_root)

    assert staged.version == "20261124-abcdef1"
    version_dir = stage_dir / DATASET_BUCKET / "datasets" / "ds" / staged.version
    manifest_bytes = (version_dir / "manifest.json").read_bytes()
    assert staged.sha256 == hashlib.sha256(manifest_bytes).hexdigest()
    assert capsys.readouterr().out == (
        f"version: {staged.version}\nmanifest_sha256: {staged.sha256}\n"
    )


def _next(tmp_path: Path, client: FakeS3) -> str:
    return next_free_version(
        tmp_path, "bkt", partial(dataset_prefix, "ds"), git_sha="abc1234def5678", client=client
    )


def test_next_version_appends_first_free_counter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(stage, "datetime", _Clock)
    assert _next(tmp_path, FakeS3()) == "20261124-abc1234"
    base = tmp_path / "bkt" / "datasets" / "ds"
    (base / "20261124-abc1234").mkdir(parents=True)
    assert _next(tmp_path, FakeS3()) == "20261124-abc1234-2"
    (base / "20261124-abc1234-2").mkdir()
    assert _next(tmp_path, FakeS3()) == "20261124-abc1234-3"


def test_next_version_counts_a_version_published_in_the_bucket_as_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(stage, "datetime", _Clock)
    client = FakeS3()
    client.put("bkt", "datasets/ds/20261124-abc1234/manifest.json", b"{}")
    assert _next(tmp_path, client) == "20261124-abc1234-2"
    client.put("bkt", "datasets/ds/20261124-abc1234-2/manifest.json", b"{}")
    assert _next(tmp_path, client) == "20261124-abc1234-3"
