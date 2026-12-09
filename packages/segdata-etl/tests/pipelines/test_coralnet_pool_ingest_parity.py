"""``kedro run --pipelines=coralnet_pool_ingest`` stages what ``segdata pool ingest coralnet`` stages.

Both run on one ``RecordingS3``, each into its own stage dir and cache; the staged trees must
match file for file, the probe checkpoints and ``copies.jsonl`` included, the recorded command and
wall-clock stamp aside.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from coralnet.test_ingest import (  # noqa: F401
    JPEG,
    SRC,
    RecordingS3,
    _Clock,
    _crc8,
    _fixture_build,
    _key,
    _put_build,
    clock,
    source,
    staging,
)
from kedro_run import run_pipeline, unwrapped
from seed_fixtures import publish_pool

from segdata_etl import cli
from segdata_etl.datasets.coralnet import ingest
from segdata_etl.pipelines.external_pool_ingest.nodes import EmptiedGroups
from segdata_spec import DATASET_BUCKET

POOL = Path(DATASET_BUCKET) / "pool" / "coralnet"


@pytest.fixture
def client(staging: RecordingS3, monkeypatch: pytest.MonkeyPatch) -> RecordingS3:  # noqa: F811
    """One fake, the S3 client of both the old command and every catalog dataset."""
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: staging)
    return staging


def _segdata(tmp_path: Path, *extra: str) -> None:
    """Run ``segdata pool ingest coralnet`` into the ``old`` stage dir and cache."""
    argv = ["pool", "ingest", "coralnet", "--stage-dir", str(tmp_path / "old")]
    argv += ["--cache-dir", str(tmp_path / "old-cache"), "--build-run", "run1", "--workers", "1"]
    assert cli.main([*argv, *extra]) == 0


def _kedro(tmp_path: Path, source_ids: str = "all") -> None:
    """Run ``coralnet_pool_ingest`` into the ``new`` stage dir and cache."""
    params = {
        "build_run": "run1",
        "source_ids": source_ids,
        "stage_dir": str(tmp_path / "new"),
        "cache_dir": str(tmp_path / "new-cache"),
        "workers": 1,
    }
    run_pipeline("coralnet_pool_ingest", params)


def _normalised(path: Path) -> bytes | dict[str, Any]:
    """A file's bytes; an ``ingest.json`` parsed, less the command and the stamp."""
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


def _assert_same_stage(tmp_path: Path) -> dict[str, bytes | dict[str, Any]]:
    """Assert both stage dirs hold the same tree; return it."""
    old, new = _tree(tmp_path / "old"), _tree(tmp_path / "new")
    assert any(name.endswith("copies.jsonl") for name in old)
    assert new == old
    return new


def _groups(tree: dict[str, Any]) -> set[str]:
    return {Path(name).relative_to(POOL).parts[0] for name in tree if name.startswith(str(POOL))}


def _copy_destinations(tree: dict[str, Any], group: str) -> list[str]:
    return sorted(
        json.loads(line)["dst_key"]
        for name, content in tree.items()
        if name.startswith(f"{POOL}/{group}/") and name.endswith("copies.jsonl")
        for line in content.decode().splitlines()
    )


def test_a_first_ingest_stages_the_same_tree(client: RecordingS3, tmp_path: Path) -> None:
    _segdata(tmp_path)
    _kedro(tmp_path)

    tree = _assert_same_stage(tmp_path)
    assert _groups(tree) == {"_labels", "s1", "s2"}
    assert _copy_destinations(tree, "s1") == ["images/coralnet/s1/10.jpg"]


def test_a_reingest_that_reuses_unchanged_images_stages_the_same_tree(
    client: RecordingS3, tmp_path: Path
) -> None:
    _segdata(tmp_path)
    _kedro(tmp_path)
    publish_pool(client, tmp_path / "old")
    first = _tree(tmp_path / "new")
    client.heads.clear()

    _segdata(tmp_path)
    client.heads.clear()
    _kedro(tmp_path)

    assert _assert_same_stage(tmp_path).keys() == first.keys()
    assert client.image_heads() == []


def test_a_changed_image_stages_the_same_crc_suffixed_key(
    client: RecordingS3,
    tmp_path: Path,
    clock: _Clock,  # noqa: F811
) -> None:
    _segdata(tmp_path)
    _kedro(tmp_path)
    publish_pool(client, tmp_path / "old")
    changed = JPEG[:-3] + bytes([JPEG[-3] ^ 0xFF]) + JPEG[-2:]
    client.put(SRC, _key(1, "10"), changed)
    clock.day = datetime(2026, 12, 2, 9, tzinfo=UTC)

    _segdata(tmp_path)
    _kedro(tmp_path)

    tree = _assert_same_stage(tmp_path)
    assert f"images/coralnet/s1/10~{_crc8(changed)}.jpg" in _copy_destinations(tree, "s1")


def test_a_resumed_run_reads_the_same_checkpoint_and_skips_its_probes(
    client: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "_CHECKPOINT_BATCH", 1)
    monkeypatch.setattr(ingest, "_CHECKPOINT_EVERY", 1)
    _put_build(client, "run1", _fixture_build(annotate_12=True))

    client.heads.clear()
    client.fail_on_head = 2
    with pytest.raises(RuntimeError, match="interrupted"):
        _segdata(tmp_path)
    client.fail_on_head = None
    client.heads.clear()
    _segdata(tmp_path)
    old_heads = client.image_heads()

    client.heads.clear()
    client.fail_on_head = 2
    with pytest.raises(Exception) as caught:
        _kedro(tmp_path)
    assert str(unwrapped(caught.value)) == "interrupted"
    client.fail_on_head = None
    client.heads.clear()
    _kedro(tmp_path)

    _assert_same_stage(tmp_path)
    assert client.image_heads() == old_heads == [_key(1, "12"), _key(2, "20")]


def test_a_source_ids_subset_stages_the_same_tree(client: RecordingS3, tmp_path: Path) -> None:
    _segdata(tmp_path, "--source-ids", "2")
    _kedro(tmp_path, source_ids="2")

    assert _groups(_assert_same_stage(tmp_path)) == {"_labels", "s2"}


def test_an_emptied_source_is_refused_after_the_others_are_staged(
    client: RecordingS3, tmp_path: Path
) -> None:
    del client.objects[(SRC, _key(2, "20"))]

    with pytest.raises(EmptiedGroups, match="s2"):
        _kedro(tmp_path)

    assert _groups(_tree(tmp_path / "new")) == {"_labels", "s1"}
