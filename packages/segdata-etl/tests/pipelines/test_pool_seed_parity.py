"""``kedro run --pipelines=pool_seed`` stages what ``segdata pool seed`` stages.

Both run on one ``FakeS3``, each into its own stage dir and cache, from the same staged source
versions; the staged trees must match file for file, the recorded command and wall-clock stamp
aside, and so must the selection YAMLs.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from kedro_run import run_pipeline
from pool.test_seed import (  # noqa: F401
    NEW,
    OLD,
    images_table,
    points_table,
    repo,
    run_cli,
    stage_source,
    two_group_dense_source,
    two_group_source,
)
from pool.test_stage import FAMILY
from s3_fake import FakeS3

from segdata_spec.manifest import ImageStore, Pin


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    """One fake, the S3 client of both the old command and every catalog dataset."""
    fake = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: fake)
    return fake


def _segdata(client: FakeS3, tmp_path: Path, pin: Pin, *extra: str) -> None:
    argv = ["pool", "seed", "--dataset", pin.name, "--version", pin.version]
    argv += ["--manifest-sha256", pin.manifest_sha256]
    argv += ["--stage-dir", str(tmp_path / "old"), "--cache-dir", str(tmp_path / "old-cache")]
    argv += ["--selection-out", str(tmp_path / "repo" / "old.yaml"), *extra]
    assert run_cli(client, argv) == 0


def _kedro(tmp_path: Path, pin: Pin, **extra: str) -> None:
    params = {
        "dataset": pin.name,
        "dataset_version": pin.version,
        "manifest_sha256": pin.manifest_sha256,
        "stage_dir": str(tmp_path / "new"),
        "cache_dir": str(tmp_path / "new-cache"),
        "selection_out": "new.yaml",
        **extra,
    }
    run_pipeline("pool_seed", params)


def _copy_sources(tmp_path: Path) -> None:
    """Copy the source versions staged under ``old`` to ``new``, so both seed the same bytes."""
    shutil.copytree(tmp_path / "old", tmp_path / "new")


def _normalised(path: Path) -> bytes | dict[str, Any]:
    """A file's bytes; a manifest or ``ingest.json`` parsed, less the command and the stamp."""
    if path.name not in ("manifest.json", "ingest.json"):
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


def _assert_same_outputs(tmp_path: Path) -> dict[str, bytes | dict[str, Any]]:
    old, new = _tree(tmp_path / "old"), _tree(tmp_path / "new")
    assert any(name.endswith("ingest.json") for name in old)
    assert new == old
    repo_dir = tmp_path / "repo"
    assert (repo_dir / "new.yaml").read_text() == (repo_dir / "old.yaml").read_text()
    return new


def _ingests(tree: dict[str, bytes | dict[str, Any]], group: str) -> list[str]:
    return sorted(name for name in tree if f"/{group}/" in name and name.endswith("ingest.json"))


def test_a_first_points_seed_stages_the_same_tree(
    repo: Path,  # noqa: F811
    client: FakeS3,
    tmp_path: Path,
) -> None:
    pin = two_group_source(tmp_path / "old")
    _copy_sources(tmp_path)

    _segdata(client, tmp_path, pin)
    _kedro(tmp_path, pin)

    tree = _assert_same_outputs(tmp_path)
    assert [len(_ingests(tree, group)) for group in ("s1", "s2", "_labels")] == [1, 1, 1]


def test_a_dense_seed_stages_the_same_tree(
    repo: Path,  # noqa: F811
    client: FakeS3,
    tmp_path: Path,
) -> None:
    pin = two_group_dense_source(tmp_path / "old")
    _copy_sources(tmp_path)

    _segdata(client, tmp_path, pin)
    _kedro(tmp_path, pin)

    tree = _assert_same_outputs(tmp_path)
    (part,) = (tree[name] for name in _ingests(tree, "s1"))
    assert isinstance(part, dict)
    assert part["kind"] == "dense"


def test_a_reseed_of_a_newer_version_reuses_the_same_parts_and_registry(
    repo: Path,  # noqa: F811
    client: FakeS3,
    tmp_path: Path,
) -> None:
    stage = tmp_path / "old"
    old = two_group_source(stage)
    images = images_table([("c", "s1"), ("b", "s2"), ("a", "s1")])
    points = points_table([("c", 5, 5, 1), ("b", 9, 9, 1), ("a", 3, 4, 1), ("c", 1, 1, 1)])
    new = stage_source(stage, NEW, images, points, dropped={"blank": 2})
    _copy_sources(tmp_path)

    for pin in (old, new, new):
        _segdata(client, tmp_path, pin)
        _kedro(tmp_path, pin)

    tree = _assert_same_outputs(tmp_path)
    assert [len(_ingests(tree, group)) for group in ("s1", "s2", "_labels")] == [1, 2, 2]


def test_a_family_param_seeds_a_version_outside_the_family_image_store_alike(
    repo: Path,  # noqa: F811
    client: FakeS3,
    tmp_path: Path,
) -> None:
    store = ImageStore(bucket="external", prefix="catlin/", owner="external")
    images = images_table([("a", "s1"), ("b", "s2")])
    points = points_table([("a", 1, 1, 1), ("b", 2, 2, 1)])
    pin = stage_source(tmp_path / "old", OLD, images, points, store=store)
    _copy_sources(tmp_path)

    _segdata(client, tmp_path, pin, "--family", FAMILY)
    _kedro(tmp_path, pin, family=FAMILY)

    tree = _assert_same_outputs(tmp_path)
    assert len(_ingests(tree, "s1")) == 1
