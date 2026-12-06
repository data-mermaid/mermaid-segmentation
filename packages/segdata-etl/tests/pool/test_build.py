"""Tests for ``segdata version build``: a schema_version 2 version resolved from pool parts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from s3_fake import FakeS3

from pool.test_seed import (  # noqa: F401
    DATASET,
    MAPPING,
    NEW,
    OLD,
    images_table,
    ingest_dirs,
    points_table,
    publish_pool,
    repo,
    run_cli,
    run_seed,
    stage_source,
    staged_ref,
)
from pool.test_selection import config
from pool.test_stage import FAMILY, REPO, SOURCE, STORE, labels_table, part_tables
from segdata_etl.pool.stage import stage_group_part
from segdata_spec import DATASET_BUCKET
from segdata_spec.manifest import LabelMapping
from segdata_spec.stage import stage_registry

_TABLES = ("images.parquet", "points.parquet", "labels.parquet", "stats/label_counts.parquet")


def run_build(client: FakeS3, tmp_path: Path, selection: Path) -> int:
    return run_cli(
        client,
        [
            "version",
            "build",
            "--selection",
            str(selection),
            "--stage-dir",
            str(tmp_path / "stage"),
            "--cache-dir",
            str(tmp_path / "cache"),
        ],
    )


def built_version_dir(stage: Path, skip: str = "") -> Path:
    root = stage / DATASET_BUCKET / "datasets" / DATASET
    (built,) = [p for p in root.iterdir() if p.name != skip]
    return built


def test_seed_then_build_reproduces_a_sorted_source_version_byte_for_byte(repo, tmp_path):  # noqa: F811
    stage = tmp_path / "stage"
    images = images_table([("a", "s1"), ("b", "s2"), ("c", "s1")])
    points = points_table([("a", 3, 4, 1), ("b", 1, 1, 1), ("c", 1, 1, 1), ("c", 5, 5, 1)])
    pin = stage_source(stage, OLD, images, points)
    source_dir = stage / DATASET_BUCKET / "datasets" / DATASET / OLD
    selection = repo / "sel.yaml"
    assert run_seed(FakeS3(), tmp_path, pin, "--selection-out", str(selection)) == 0
    fake = FakeS3()
    publish_pool(fake, stage)

    assert run_build(fake, tmp_path, selection) == 0

    built = built_version_dir(stage, skip=OLD)
    for name in _TABLES:
        assert (built / name).read_bytes() == (source_dir / name).read_bytes(), name
    manifest = json.loads((built / "manifest.json").read_bytes())
    pool = stage / DATASET_BUCKET / "pool" / FAMILY
    (s1,), (s2,), (labels,) = (sorted((pool / g).iterdir()) for g in ("s1", "s2", "_labels"))
    assert manifest["schema_version"] == 2
    assert manifest["pool"] == FAMILY
    assert manifest["labels_ingest"] == labels.name
    assert manifest["label_mapping"] == MAPPING.model_dump(mode="json")
    assert manifest["ingests"] == [
        staged_ref(stage, "s1", s1).model_dump(),
        staged_ref(stage, "s2", s2).model_dump(),
    ]


def test_built_version_drops_are_the_sum_of_its_parts_drops(repo, tmp_path):  # noqa: F811
    stage = tmp_path / "stage"
    refs = [
        stage_group_part(
            FakeS3(),
            stage,
            bucket=DATASET_BUCKET,
            family=FAMILY,
            group=group,
            kind="points",
            part_tables=part_tables(group, [image_id]),
            image_store=STORE,
            source=SOURCE,
            etl_package="segdata-etl",
            etl_command="test",
            dropped=dropped,
            repo=REPO,
        )[0]
        for group, image_id, dropped in (("s1", "a", {"a": 1}), ("s2", "b", {"a": 2, "b": 3}))
    ]
    registry, _ = stage_registry(
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        labels=labels_table(),
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        repo=REPO,
    )
    fake = FakeS3()
    publish_pool(fake, stage)
    selection = repo / "sel.yaml"
    selection.write_text(
        yaml.safe_dump(
            config(
                dataset=DATASET,
                pinned={ref.group: ref.ingest_id for ref in refs},
                labels_ingest=registry.ingest_id,
            )
        )
    )

    assert run_build(fake, tmp_path, selection) == 0

    manifest = json.loads((built_version_dir(stage) / "manifest.json").read_bytes())
    assert manifest["stats"]["dropped"] == {"a": 3, "b": 3}


def test_a_dense_selection_is_refused_and_nothing_is_staged(repo, tmp_path):  # noqa: F811
    stage = tmp_path / "stage"
    registry, _ = stage_registry(
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        labels=labels_table(),
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        repo=REPO,
    )
    fake = FakeS3()
    publish_pool(fake, stage)
    selection = repo / "sel.yaml"
    selection.write_text(
        yaml.safe_dump(config(dataset=DATASET, kind="dense", labels_ingest=registry.ingest_id))
    )

    with pytest.raises(ValueError, match="points selections only"):
        run_build(fake, tmp_path, selection)

    assert not (stage / DATASET_BUCKET / "datasets").exists()


def test_reseeding_unchanged_labels_with_new_provenance_stages_and_builds_from_a_new_registry(
    repo,  # noqa: F811
    tmp_path,
):
    stage = tmp_path / "stage"
    images = images_table([("a", "s1"), ("b", "s2")])
    points = points_table([("a", 3, 4, 1), ("b", 1, 1, 1)])
    old = stage_source(stage, OLD, images, points, dropped={"blank": 1})
    assert run_seed(FakeS3(), tmp_path, old) == 0
    other = LabelMapping(source="identity", sha256="8" * 64, n_labels=1, n_mapped=0)
    new = stage_source(stage, NEW, images, points, dropped={"blank": 2}, label_mapping=other)
    selection = repo / "sel.yaml"

    assert run_seed(FakeS3(), tmp_path, new, "--selection-out", str(selection)) == 0

    registries = {
        json.loads((d / "ingest.json").read_bytes())["seed"]["pin"]["version"]: d.name
        for d in ingest_dirs(stage, "_labels")
    }
    assert sorted(registries) == [OLD, NEW]
    assert yaml.safe_load(selection.read_text())["labels_ingest"] == registries[NEW]
    fake = FakeS3()
    publish_pool(fake, stage)
    assert run_build(fake, tmp_path, selection) == 0
    root = stage / DATASET_BUCKET / "datasets" / DATASET
    (built,) = [p for p in root.iterdir() if p.name not in (OLD, NEW)]
    manifest = json.loads((built / "manifest.json").read_bytes())
    assert manifest["label_mapping"] == other.model_dump(mode="json")
