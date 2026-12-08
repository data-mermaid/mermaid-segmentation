"""``kedro run --pipelines=<family>_pool_ingest`` stages what ``segdata pool ingest <family>`` stages.

Both run on one ``FakeS3``; the staged trees must match file for file, the recorded command aside.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from datasets import (
    test_benthos_yuval,
    test_catlin_seaview,
    test_moorea_labeled_corals,
    test_pacific_labeled_corals,
)
from datasets.conftest import (
    INGEST_BUCKET,
    crc8,
    ingest_args,
    jpeg,
    make_repo,
    mask_png,
    publish_fixture_taxonomy,
)
from kedro_run import run_pipeline, unwrapped
from pool.test_seed import publish_pool
from s3_fake import FakeS3
from taxonomy_fixtures import TAXONOMY_VERSION

from segdata_etl.catalog_datasets import (
    CuratedLabelMapDataset,
    IngestedPrefixDataset,
    PoolFamilyStateDataset,
)
from segdata_etl.pipelines.external_pool_ingest.nodes import EmptiedGroups
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState

DIRTY_GIT = GitState(sha="abc1234", dirty=True, pushed=True)
# Each family's fixture ingest prefix, written with its defaults.
INGESTED: dict[str, Callable[[FakeS3], Any]] = {
    "catlin_seaview": test_catlin_seaview._ingested,
    "moorea_labeled_corals": test_moorea_labeled_corals._ingested,
    "pacific_labeled_corals": test_pacific_labeled_corals._ingested,
    "benthos_yuval": test_benthos_yuval._ingested,
}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    client = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: client)
    return client


def _segdata(family: str, s3: FakeS3, stage: Path, taxonomy_sha: str) -> int:
    args = ingest_args(family, stage, taxonomy_sha)
    status: int = args.run(args, s3)
    return status


def _kedro(family: str, stage: Path, taxonomy_sha: str) -> None:
    params = {
        "stage_dir": str(stage),
        "cache_dir": str(stage.parent / "cache"),
        "taxonomy_version": TAXONOMY_VERSION,
        "taxonomy_manifest_sha256": taxonomy_sha,
        "workers": 2,
    }
    run_pipeline(f"{family}_pool_ingest", params)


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


def _plan(tree: dict[str, bytes | dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """The rows of every staged ``name`` plan file of ``tree``, in path order."""
    lines = [v for k, v in tree.items() if k.endswith(name)]
    return [
        json.loads(line) for blob in lines if isinstance(blob, bytes) for line in blob.splitlines()
    ]


@pytest.mark.parametrize("family", sorted(INGESTED))
def test_kedro_stages_the_same_tree_as_segdata(
    family: str, s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    INGESTED[family](s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)

    assert _segdata(family, s3, tmp_path / "old" / "stage", taxonomy_sha) == 0
    _kedro(family, tmp_path / "new" / "stage", taxonomy_sha)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert len(old) > 0
    assert new == old


def test_kedro_records_its_run_line_less_workers_and_cache_as_the_command(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    test_catlin_seaview._ingested(s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "stage"

    _kedro("catlin_seaview", stage, taxonomy_sha)

    commands = {json.loads(p.read_bytes())["etl"]["command"] for p in stage.rglob("ingest.json")}
    assert commands == {
        "kedro run --pipelines=catlin_seaview_pool_ingest --params=stage_dir="
        f"{stage},taxonomy_manifest_sha256={taxonomy_sha},taxonomy_version={TAXONOMY_VERSION}"
    }


def test_kedro_keys_changed_bytes_of_a_published_image_as_segdata_does(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    family = "moorea_labeled_corals"
    test_moorea_labeled_corals._ingested(s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    first = tmp_path / "first" / "stage"
    assert _segdata(family, s3, first, taxonomy_sha) == 0
    publish_pool(s3, first)
    changed = jpeg(9, 9)
    s3.put(INGEST_BUCKET, test_moorea_labeled_corals.PREFIX + "images/2008/mcr_a.jpg", changed)

    assert _segdata(family, s3, tmp_path / "old" / "stage", taxonomy_sha) == 0
    _kedro(family, tmp_path / "new" / "stage", taxonomy_sha)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert new == old
    assert [copy["dst_key"] for copy in _plan(new, "copies.jsonl")] == [
        f"images/{family}/2008/mcr_a~{crc8(changed)}.jpg"
    ]


def test_kedro_stages_changed_bytes_of_a_published_mask_as_segdata_does(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    family = "benthos_yuval"
    test_benthos_yuval._ingested(s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    first = tmp_path / "first" / "stage"
    assert _segdata(family, s3, first, taxonomy_sha) == 0
    publish_pool(s3, first)
    # The same labels in other places, so the mask still passes the dense check.
    changed = mask_png(test_benthos_yuval.MASK_RS24_0_0[::-1])
    s3.put(INGEST_BUCKET, test_benthos_yuval.PREFIX + "labels/RS24/0_0.png", changed)

    assert _segdata(family, s3, tmp_path / "old" / "stage", taxonomy_sha) == 0
    _kedro(family, tmp_path / "new" / "stage", taxonomy_sha)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert new == old
    suffixed = f"images/{family}/RS24/RS24_0_0~{crc8(changed)}_mask.png"
    assert [upload["dst_key"] for upload in _plan(new, "uploads.jsonl")] == [suffixed]
    assert [k for k in new if not k.startswith(f"{DATASET_BUCKET}/pool/")] == [
        f"{DATASET_BUCKET}/{suffixed}"
    ]


def test_kedro_fails_after_staging_when_a_region_loses_every_image(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    unreadable = {("ATL", "1001"): b"", ("ATL", "1002"): b"", ("PAC_USA", "2001"): jpeg(5, 3)}
    test_catlin_seaview._ingested(s3, images=unreadable)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "new" / "stage"

    assert _segdata("catlin_seaview", s3, tmp_path / "old" / "stage", taxonomy_sha) == 1
    with pytest.raises(EmptiedGroups, match="ATL"):
        _kedro("catlin_seaview", stage, taxonomy_sha)

    assert _tree(stage) == _tree(tmp_path / "old" / "stage")


@pytest.mark.parametrize("family", ["catlin_seaview", "benthos_yuval"])
def test_kedro_refuses_an_unpublishable_tree_before_reading_the_ingest_prefix(
    family: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    INGESTED[family](s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: DIRTY_GIT)
    s3.calls.clear()

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        _kedro(family, tmp_path / "stage", taxonomy_sha)

    assert isinstance(unwrapped(caught.value), PublishRefused)
    assert [call for call in s3.calls if call[1] == INGEST_BUCKET] == []
    assert [
        key
        for op, _, key, _ in s3.calls
        if op in {"get", "head"} and ("images/" in key or "labels/" in key)
    ] == []


@pytest.mark.parametrize("family", ["catlin_seaview", "benthos_yuval"])
def test_each_shared_load_runs_once_per_run(
    family: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    INGESTED[family](s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    loaded: list[str] = []
    for cls in (IngestedPrefixDataset, CuratedLabelMapDataset, PoolFamilyStateDataset):
        original = cls.load

        def counting(
            self: Any, original: Callable[..., Any] = original, name: str = cls.__name__
        ) -> Any:
            loaded.append(name)
            return original(self)

        monkeypatch.setattr(cls, "load", counting)

    _kedro(family, tmp_path / "stage", taxonomy_sha)

    assert sorted(loaded) == [
        "CuratedLabelMapDataset",
        "IngestedPrefixDataset",
        "PoolFamilyStateDataset",
    ]
