"""``kedro run --pipelines=catlin_seaview_pool_ingest`` stages what ``segdata pool ingest`` stages.

Both run on one ``FakeS3``; the staged trees must match file for file, the recorded command aside.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from datasets.conftest import (
    INGEST_BUCKET,
    crc8,
    ingest_args,
    jpeg,
    make_repo,
    publish_fixture_taxonomy,
)
from datasets.test_catlin_seaview import PREFIX, _ingested
from kedro_run import run_pipeline, unwrapped
from pool.test_seed import publish_pool
from s3_fake import FakeS3
from taxonomy_fixtures import TAXONOMY_VERSION

from segdata_etl.pipelines.catlin_seaview_pool_ingest.nodes import EmptiedGroups
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState

PIPELINE = "catlin_seaview_pool_ingest"
DIRTY_GIT = GitState(sha="abc1234", dirty=True, pushed=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    client = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: client)
    return client


def _segdata(s3: FakeS3, stage: Path, taxonomy_sha: str) -> int:
    args = ingest_args("catlin_seaview", stage, taxonomy_sha)
    status: int = args.run(args, s3)
    return status


def _kedro(stage: Path, taxonomy_sha: str) -> None:
    params = {
        "stage_dir": str(stage),
        "cache_dir": str(stage.parent / "cache"),
        "taxonomy_version": TAXONOMY_VERSION,
        "taxonomy_manifest_sha256": taxonomy_sha,
        "workers": 2,
    }
    run_pipeline(PIPELINE, params)


def _normalised(path: Path) -> bytes | dict[str, Any]:
    """A file's bytes; an ``ingest.json`` parsed, less the command and the wall-clock stamp."""
    if path.name != "ingest.json":
        return path.read_bytes()
    record: dict[str, Any] = json.loads(path.read_bytes())
    del record["etl"]["command"]
    del record["created_at"]
    return record


def _tree(stage: Path) -> dict[str, bytes | dict[str, Any]]:
    return {
        path.relative_to(stage).as_posix(): _normalised(path)
        for path in sorted(stage.rglob("*"))
        if path.is_file()
    }


def test_kedro_stages_the_same_tree_as_segdata(s3: FakeS3, repo: Path, tmp_path: Path) -> None:
    _ingested(s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)

    assert _segdata(s3, tmp_path / "old" / "stage", taxonomy_sha) == 0
    _kedro(tmp_path / "new" / "stage", taxonomy_sha)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert len(old) > 0
    assert new == old


def test_kedro_records_its_run_line_less_workers_and_cache_as_the_command(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    _ingested(s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "stage"

    _kedro(stage, taxonomy_sha)

    commands = {json.loads(p.read_bytes())["etl"]["command"] for p in stage.rglob("ingest.json")}
    assert commands == {
        f"kedro run --pipelines={PIPELINE} --params=stage_dir={stage},"
        f"taxonomy_manifest_sha256={taxonomy_sha},taxonomy_version={TAXONOMY_VERSION}"
    }


def test_kedro_keys_changed_bytes_of_a_published_image_as_segdata_does(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    _ingested(s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    first = tmp_path / "first" / "stage"
    assert _segdata(s3, first, taxonomy_sha) == 0
    publish_pool(s3, first)
    changed = jpeg(9, 9)
    s3.put(INGEST_BUCKET, PREFIX + "images/ATL/1001.jpg", changed)

    assert _segdata(s3, tmp_path / "old" / "stage", taxonomy_sha) == 0
    _kedro(tmp_path / "new" / "stage", taxonomy_sha)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert new == old
    (copies,) = [v for k, v in new.items() if k.endswith("copies.jsonl")]
    assert isinstance(copies, bytes)
    assert [json.loads(line)["dst_key"] for line in copies.splitlines()] == [
        f"images/catlin_seaview/ATL/1001~{crc8(changed)}.jpg"
    ]


def test_kedro_fails_after_staging_when_a_region_loses_every_image(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    unreadable = {("ATL", "1001"): b"", ("ATL", "1002"): b"", ("PAC_USA", "2001"): jpeg(5, 3)}
    _ingested(s3, images=unreadable)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "new" / "stage"

    assert _segdata(s3, tmp_path / "old" / "stage", taxonomy_sha) == 1
    with pytest.raises(EmptiedGroups, match="ATL"):
        _kedro(stage, taxonomy_sha)

    assert _tree(stage) == _tree(tmp_path / "old" / "stage")


def test_kedro_refuses_an_unpublishable_tree_before_probing_any_image(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ingested(s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: DIRTY_GIT)

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        _kedro(tmp_path / "stage", taxonomy_sha)

    assert isinstance(unwrapped(caught.value), PublishRefused)
    assert [key for _, _, key, _ in s3.ops("get") if "/images/" in key] == []
