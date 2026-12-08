"""``kedro run --pipelines=version_build`` stages what ``segdata version build`` stages.

Both run on one ``FakeS3``, each into its own stage dir and cache; the staged trees must match file
for file, the manifest's recorded command and wall-clock stamp aside.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from kedro_run import run_pipeline
from pool.test_build import _curate_files, _mapped_selection
from pool.test_seed import DATASET, publish_pool, repo, run_cli  # noqa: F401
from pool.test_selection import config
from pool.test_stage import FAMILY, REPO, SOURCE, STORE, labels_table, part_tables
from s3_fake import FakeS3

from segdata_spec import DATASET_BUCKET
from segdata_spec.manifest import IngestRef, Pin
from segdata_spec.stage import stage_part, stage_registry


@pytest.fixture
def patched_client(monkeypatch: pytest.MonkeyPatch) -> list[FakeS3]:
    """Route every catalog dataset's S3 client to the fake each test appends."""
    clients: list[FakeS3] = []
    monkeypatch.setattr(
        "segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: clients[0]
    )
    return clients


def _segdata(client: FakeS3, tmp_path: Path, selection: Path) -> int:
    argv = ["version", "build", "--selection", str(selection)]
    argv += ["--stage-dir", str(tmp_path / "old"), "--cache-dir", str(tmp_path / "old-cache")]
    return run_cli(client, argv)


def _kedro(tmp_path: Path, selection: str) -> None:
    params = {
        "selection": selection,
        "stage_dir": str(tmp_path / "new"),
        "cache_dir": str(tmp_path / "new-cache"),
    }
    run_pipeline("version_build", params)


def _normalised(path: Path) -> bytes | dict[str, Any]:
    """A file's bytes; a ``manifest.json`` parsed, less the command and the wall-clock stamp."""
    if path.name != "manifest.json":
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


def _assert_same_trees(tmp_path: Path) -> dict[str, bytes | dict[str, Any]]:
    old, new = _tree(tmp_path / "old"), _tree(tmp_path / "new")
    assert any(name.endswith("manifest.json") for name in old)
    assert new == old
    return new


def _stage_part(stage: Path, group: str, image_ids: list[str]) -> IngestRef:
    _, ref = stage_part(
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        group=group,
        kind="points",
        part_tables=part_tables(group, image_ids),
        image_store=STORE,
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        dropped={"blank": len(image_ids)},
        created_at=datetime.now(UTC),
        repo=REPO,
    )
    return ref


def _publish_points_pool(client: FakeS3, tmp_path: Path, groups: dict[str, list[str]]) -> str:
    """Stage and publish a part per group and a registry; return the registry's ingest_id."""
    stage = tmp_path / "stage"
    for group, image_ids in groups.items():
        _stage_part(stage, group, image_ids)
    registry, _ = stage_registry(
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        labels=labels_table(),
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        created_at=datetime.now(UTC),
        repo=REPO,
    )
    publish_pool(client, stage)
    return registry.ingest_id


def test_an_identity_latest_selection_stages_the_same_tree(
    repo: Path,  # noqa: F811
    patched_client: list[FakeS3],
    tmp_path: Path,
) -> None:
    client = FakeS3()
    patched_client.append(client)
    _publish_points_pool(client, tmp_path, {"s1": ["a", "b"], "s2": ["c"]})
    selection = repo / "sel.yaml"
    selection.write_text(
        yaml.safe_dump(config(dataset=DATASET, policy="latest", labels_ingest=None))
    )

    assert _segdata(client, tmp_path, selection) == 0
    _kedro(tmp_path, "sel.yaml")

    _assert_same_trees(tmp_path)


def test_a_latest_selection_leaves_out_the_groups_its_exclusions_file_rejects(
    repo: Path,  # noqa: F811
    patched_client: list[FakeS3],
    tmp_path: Path,
) -> None:
    client = FakeS3()
    patched_client.append(client)
    _publish_points_pool(client, tmp_path, {"s1": ["a"], "s2": ["b"], "s3": ["c"]})
    (repo / "excl.csv").write_text("source_id,kind,reason\n2,rejected,why\n")
    selection = repo / "sel.yaml"
    selection.write_text(
        yaml.safe_dump(
            config(dataset=DATASET, policy="latest", labels_ingest=None, exclusions="excl.csv")
        )
    )

    assert _segdata(client, tmp_path, selection) == 0
    _kedro(tmp_path, "sel.yaml")

    tree = _assert_same_trees(tmp_path)
    (manifest,) = [v for k, v in tree.items() if k.endswith("manifest.json")]
    assert isinstance(manifest, dict)
    assert [ref["group"] for ref in manifest["ingests"]] == ["s1", "s3"]


def test_a_pinned_selection_with_an_exclusions_file_stages_the_same_tree(
    repo: Path,  # noqa: F811
    patched_client: list[FakeS3],
    tmp_path: Path,
) -> None:
    client = FakeS3()
    patched_client.append(client)
    stage = tmp_path / "stage"
    s1 = _stage_part(stage, "s1", ["a"])
    _stage_part(stage, "s2", ["b"])
    s3 = _stage_part(stage, "s3", ["c"])
    labels_ingest = _publish_points_pool(client, tmp_path, {})
    (repo / "excl.csv").write_text("source_id,kind,reason\n2,rejected,why\n")
    selection = repo / "sel.yaml"
    pinned = {"s1": s1.ingest_id, "s3": s3.ingest_id}
    selection.write_text(
        yaml.safe_dump(
            config(
                dataset=DATASET, pinned=pinned, labels_ingest=labels_ingest, exclusions="excl.csv"
            )
        )
    )

    assert _segdata(client, tmp_path, selection) == 0
    _kedro(tmp_path, "sel.yaml")

    tree = _assert_same_trees(tmp_path)
    (manifest,) = [v for k, v in tree.items() if k.endswith("manifest.json")]
    assert isinstance(manifest, dict)
    assert [ref["group"] for ref in manifest["ingests"]] == ["s1", "s3"]


def test_a_mapped_selection_with_curate_stages_the_same_tree(
    repo: Path,  # noqa: F811
    patched_client: list[FakeS3],
    tmp_path: Path,
) -> None:
    overrides = pd.DataFrame(
        {"image_id": ["b", "b", "z"], "row": [7, 8, 3], "col": [6, 6, 3], "coralnet_id": [1, 1, 1]}
    )
    keys = {"s1": {"a": "a.jpg", "b": "b.jpg"}, "s2": {"c": "c.jpg"}}
    client, selection, _, _ = _mapped_selection(
        repo, tmp_path, keys, curate=_curate_files(repo, overrides)
    )
    patched_client.append(client)

    assert _segdata(client, tmp_path, selection) == 0
    _kedro(tmp_path, "sel.yaml")

    _assert_same_trees(tmp_path)


def test_a_mapped_selection_over_a_registry_on_another_taxonomy_stages_the_same_tree(
    repo: Path,  # noqa: F811
    patched_client: list[FakeS3],
    tmp_path: Path,
) -> None:
    other = Pin(name="mermaid-benthic", version="20261201-2222222", manifest_sha256="e" * 64)
    client, selection, _, _ = _mapped_selection(
        repo, tmp_path, {"s1": {"a": "a.jpg"}}, registry_taxonomy=other
    )
    patched_client.append(client)

    assert _segdata(client, tmp_path, selection) == 0
    _kedro(tmp_path, "sel.yaml")

    _assert_same_trees(tmp_path)
