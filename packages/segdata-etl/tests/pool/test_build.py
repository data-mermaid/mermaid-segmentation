"""Tests for ``segdata version build``: a schema_version 2 version resolved from pool parts."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from s3_fake import FakeS3

from pool.test_seed import (  # noqa: F401
    DATASET,
    MAPPING,
    NEW,
    OLD,
    TAXONOMY,
    images_table,
    ingest_dirs,
    points_table,
    publish_pool,
    repo,
    run_cli,
    run_seed,
    stage_source,
    staged_ref,
    two_group_dense_source,
)
from pool.test_selection import config
from pool.test_stage import FAMILY, REPO, SOURCE, STORE, labels_table, part_tables
from segdata_etl.label_maps.coralnet_api import (
    CoralNetLabelMapping,
    CoralNetLabelMappings,
)
from segdata_etl.pool.build import _registry_drops
from segdata_etl.pool.stage import stage_group_part
from segdata_spec import DATASET_BUCKET
from segdata_spec.manifest import IngestRef, LabelMapping, Pin
from segdata_spec.pool import LabelRegistry, SeedInfo
from segdata_spec.schema import TaxonomyTables
from segdata_spec.stage import stage_part, stage_registry, stage_taxonomy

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
    assert manifest["schema_version"] == 3
    assert manifest["pool"] == FAMILY
    assert manifest["labels_ingest"] == {
        "ingest_id": labels.name,
        "sha256": hashlib.sha256((labels / "ingest.json").read_bytes()).hexdigest(),
    }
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
        created_at=datetime.now(UTC),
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


def _seed_with_drops(repo: Path, tmp_path: Path) -> tuple[FakeS3, Path]:  # noqa: F811
    stage = tmp_path / "stage"
    images = images_table([("a", "s1"), ("b", "s2")])
    points = points_table([("a", 3, 4, 1), ("b", 1, 1, 1)])
    pin = stage_source(stage, OLD, images, points, dropped={"a": 5, "b": 0})
    selection = repo / "sel.yaml"
    assert run_seed(FakeS3(), tmp_path, pin, "--selection-out", str(selection)) == 0
    return FakeS3(), selection


def test_a_build_of_only_seed_parts_carries_the_seeded_versions_drops(repo, tmp_path):  # noqa: F811
    fake, selection = _seed_with_drops(repo, tmp_path)
    publish_pool(fake, tmp_path / "stage")

    assert run_build(fake, tmp_path, selection) == 0

    manifest = json.loads(
        (built_version_dir(tmp_path / "stage", skip=OLD) / "manifest.json").read_bytes()
    )
    assert manifest["stats"]["dropped"] == {"a": 5, "b": 0}


def test_a_build_with_a_non_seed_part_does_not_carry_the_seeded_versions_drops(repo, tmp_path):  # noqa: F811
    stage = tmp_path / "stage"
    fake, selection = _seed_with_drops(repo, tmp_path)
    (extra,) = stage_group_part(
        FakeS3(),
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        group="s3",
        kind="points",
        part_tables=part_tables("s3", ["z"]),
        image_store=STORE,
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        dropped={"c": 2},
        repo=REPO,
    )[:1]
    publish_pool(fake, stage)
    cfg = yaml.safe_load(selection.read_text())
    cfg["pinned"] = {"s1": cfg["pinned"]["s1"], "s3": extra.ingest_id}
    selection.write_text(yaml.safe_dump(cfg))

    assert run_build(fake, tmp_path, selection) == 0

    manifest = json.loads((built_version_dir(stage, skip=OLD) / "manifest.json").read_bytes())
    assert manifest["stats"]["dropped"] == {"c": 2}


def test_a_build_of_a_second_seed_with_reused_parts_carries_that_seeds_drops(
    repo,  # noqa: F811
    tmp_path,
):
    stage = tmp_path / "stage"
    fake, _ = _seed_with_drops(repo, tmp_path)
    images = images_table([("a", "s1"), ("b", "s2")])
    points = points_table([("a", 3, 4, 1), ("b", 9, 9, 1)])
    second = stage_source(stage, NEW, images, points, dropped={"c": 7})
    selection = repo / "second.yaml"
    assert run_seed(FakeS3(), tmp_path, second, "--selection-out", str(selection)) == 0
    publish_pool(fake, stage)

    assert run_build(fake, tmp_path, selection) == 0

    root = stage / DATASET_BUCKET / "datasets" / DATASET
    (built,) = [p for p in root.iterdir() if p.name not in (OLD, NEW)]
    manifest = json.loads((built / "manifest.json").read_bytes())
    assert manifest["stats"]["dropped"] == {"c": 7}


def test_a_build_of_a_subset_of_the_seed_parts_does_not_carry_the_seeded_versions_drops(
    repo,  # noqa: F811
    tmp_path,
):
    fake, selection = _seed_with_drops(repo, tmp_path)
    publish_pool(fake, tmp_path / "stage")
    cfg = yaml.safe_load(selection.read_text())
    cfg["pinned"] = {"s1": cfg["pinned"]["s1"]}
    selection.write_text(yaml.safe_dump(cfg))

    assert run_build(fake, tmp_path, selection) == 0

    manifest = json.loads(
        (built_version_dir(tmp_path / "stage", skip=OLD) / "manifest.json").read_bytes()
    )
    assert manifest["stats"]["dropped"] == {}


def _seed_dense(repo: Path, tmp_path: Path) -> tuple[FakeS3, Path]:  # noqa: F811
    """Seed the two-group dense source, publish its pool; return the fake and the selection."""
    selection = repo / "sel.yaml"
    pin = two_group_dense_source(tmp_path / "stage")
    assert run_seed(FakeS3(), tmp_path, pin, "--selection-out", str(selection)) == 0
    fake = FakeS3()
    publish_pool(fake, tmp_path / "stage")
    return fake, selection


def test_a_seeded_dense_version_builds_back_to_its_images_and_label_counts(repo, tmp_path):  # noqa: F811
    stage = tmp_path / "stage"
    fake, selection = _seed_dense(repo, tmp_path)

    assert run_build(fake, tmp_path, selection) == 0

    source_dir = stage / DATASET_BUCKET / "datasets" / DATASET / OLD
    built = built_version_dir(stage, skip=OLD)
    # The source's images are unsorted; a built version holds them in image_id order.
    source_images = pq.read_table(source_dir / "images.parquet").sort_by("image_id")
    assert pq.read_table(built / "images.parquet").equals(source_images)
    label_counts = "stats/label_counts.parquet"
    assert pq.read_table(built / label_counts).equals(pq.read_table(source_dir / label_counts))
    assert not (built / "points.parquet").exists()


def test_an_identity_selection_on_another_taxonomy_than_its_registry_is_refused(
    repo,  # noqa: F811
    tmp_path,
):
    stage = tmp_path / "stage"
    fake, selection = _seed_dense(repo, tmp_path)
    data = yaml.safe_load(selection.read_text())
    data["taxonomy"]["version"] = "20261201-2222222"
    selection.write_text(yaml.safe_dump(data))

    with pytest.raises(ValueError, match="20261101-1111111.*20261201-2222222"):
        run_build(fake, tmp_path, selection)

    assert [p.name for p in (stage / DATASET_BUCKET / "datasets" / DATASET).iterdir()] == [OLD]


def test_an_identity_selection_with_a_taxonomy_builds_from_a_registry_without_one(
    repo,  # noqa: F811
    tmp_path,
):
    stage = tmp_path / "stage"
    ref, _ = stage_group_part(
        FakeS3(),
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        group="s1",
        kind="points",
        part_tables=part_tables("s1", ["a"]),
        image_store=STORE,
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        repo=REPO,
    )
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
    fake = FakeS3()
    publish_pool(fake, stage)
    selection = repo / "sel.yaml"
    selection.write_text(
        yaml.safe_dump(
            config(
                dataset=DATASET,
                pinned={"s1": ref.ingest_id},
                labels_ingest=registry.ingest_id,
                taxonomy=TAXONOMY.model_dump(),
            )
        )
    )

    assert run_build(fake, tmp_path, selection) == 0

    manifest = json.loads((built_version_dir(stage) / "manifest.json").read_bytes())
    assert manifest["taxonomy"] == TAXONOMY.model_dump(mode="json")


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


FETCHED_AT = "2026-11-23T10:00:00+00:00"
SNAPSHOT_RECORDS = {
    1: CoralNetLabelMapping(
        id="m1",
        benthic_attribute_id="ba-acro",
        benthic_attribute_name="Acropora",
        growth_form_id="g1",
        growth_form_name="Branching",
        provider="CoralNet",
        provider_id=1,
        provider_label="x",
    )
}
# The digest of SNAPSHOT_RECORDS: the sha256 of their canonical JSON, sorted by id and key.
SNAPSHOT_DIGEST = hashlib.sha256(
    json.dumps([SNAPSHOT_RECORDS[1]], sort_keys=True).encode()
).hexdigest()


def _stage_part_with_keys(
    stage: Path, group: str, keys: dict[str, str], dropped: dict[str, int] | None = None
) -> IngestRef:
    """Stage a part of ``group`` whose images (by image_id) have the store keys in ``keys``."""
    tables = part_tables(group, list(keys))
    images = tables["images.parquet"]
    images = images.set_column(
        images.schema.get_field_index("key"), "key", pa.array(list(keys.values()))
    )
    _, ref = stage_part(
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        group=group,
        kind="points",
        part_tables={**tables, "images.parquet": images},
        image_store=STORE,
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        dropped=dropped,
        created_at=datetime.now(UTC),
        repo=REPO,
    )
    return ref


def _publish_taxonomy(fake: FakeS3, stage: Path) -> Pin:
    _, sha = stage_taxonomy(
        stage,
        bucket=DATASET_BUCKET,
        name="mermaid-benthic",
        version="20261101-1111111",
        tables=TaxonomyTables(
            benthic_attributes=pa.table(
                {"id": ["ba-acro"], "name": ["Acropora"], "parent_id": pa.nulls(1, pa.string())}
            ),
            growth_forms=pa.table({"id": ["g1"], "name": ["Branching"]}),
        ),
        etl_package="segdata-etl",
        etl_command="test",
        source=SOURCE,
        repo=REPO,
    )
    root = stage / DATASET_BUCKET
    for path in sorted((root / "taxonomy").rglob("*")):
        if path.is_file():
            fake.put(DATASET_BUCKET, path.relative_to(root).as_posix(), path.read_bytes())
    return Pin(name="mermaid-benthic", version="20261101-1111111", manifest_sha256=sha)


def _mapped_selection(
    repo: Path,  # noqa: F811
    tmp_path: Path,
    keys: dict[str, dict[str, str]],
    curate: dict[str, str] | None = None,
    registry_taxonomy: Pin | None = None,
    part_dropped: dict[str, dict[str, int]] | None = None,
    registry_dropped: dict[str, int] | None = None,
) -> tuple[FakeS3, Path, Pin, str]:
    """Publish parts with ``keys`` (group to image_id to key), a registry and a taxonomy.

    The registry records ``registry_taxonomy``, and with ``registry_dropped`` the drops and the
    ingest_ids of the parts. ``part_dropped`` gives each named group's part its drops. Writes the snapshot and a mapped selection under
    ``repo``; returns the fake, the selection path, the taxonomy pin and the registry's ingest_id.
    """
    stage = tmp_path / "stage"
    refs = {
        group: _stage_part_with_keys(stage, group, group_keys, (part_dropped or {}).get(group))
        for group, group_keys in keys.items()
    }
    registry, _ = stage_registry(
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        labels=labels_table(),
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        taxonomy=registry_taxonomy,
        parts=None if registry_dropped is None else {g: r.ingest_id for g, r in refs.items()},
        dropped=registry_dropped,
        created_at=datetime.now(UTC),
        repo=REPO,
    )
    fake = FakeS3()
    publish_pool(fake, stage)
    taxonomy = _publish_taxonomy(fake, tmp_path / "taxonomy-stage")
    snapshot = repo / "mappings.json"
    snapshot.write_text(
        json.dumps(
            CoralNetLabelMappings(
                records=SNAPSHOT_RECORDS, source="api", fetched_at=FETCHED_AT
            ).to_json()
        )
    )
    selection = repo / "sel.yaml"
    extra: dict[str, Any] = {} if curate is None else {"curate": curate}
    selection.write_text(
        yaml.safe_dump(
            config(
                dataset="coralnet",
                policy="latest",
                labels_ingest=None,
                label_mode="mapped",
                taxonomy=taxonomy.model_dump(),
                label_mapping={
                    "path": "mappings.json",
                    "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                },
                **extra,
            )
        )
    )
    return fake, selection, taxonomy, registry.ingest_id


def pool_dir(stage: Path) -> Path:
    return stage / DATASET_BUCKET / "pool" / FAMILY


def _built(stage: Path) -> Path:
    (built,) = (stage / DATASET_BUCKET / "datasets" / "coralnet").iterdir()
    return built


def test_mapped_build_labels_carry_the_snapshot_mapping_and_record_its_provenance(
    repo,  # noqa: F811
    tmp_path,
):
    fake, selection, taxonomy, labels_ingest = _mapped_selection(
        repo, tmp_path, {"s1": {"a": "a.jpg"}}
    )

    assert run_build(fake, tmp_path, selection) == 0

    built = _built(tmp_path / "stage")
    labels = pd.read_parquet(built / "labels.parquet")
    assert labels.to_dict("records") == [
        {
            "label_id": 1,
            "name": "x",
            "mermaid_benthic_attribute_id": "ba-acro",
            "mermaid_benthic_attribute": "Acropora",
            "mermaid_growth_form": "Branching",
            "mapping_source": "mermaid_api",
        }
    ]
    manifest = json.loads((built / "manifest.json").read_bytes())
    mapping = manifest["label_mapping"]
    assert (mapping["source"], mapping["path"], mapping["git_ref"], mapping["sha256"]) == (
        "mermaid_api",
        "mappings.json",
        REPO.git.sha,
        SNAPSHOT_DIGEST,
    )
    assert mapping["fetched_at"].startswith("2026-11-23T10:00:00")
    assert manifest["taxonomy"] == taxonomy.model_dump(mode="json")
    registry_json = pool_dir(tmp_path / "stage") / "_labels" / labels_ingest / "ingest.json"
    assert manifest["labels_ingest"] == {
        "ingest_id": labels_ingest,
        "sha256": hashlib.sha256(registry_json.read_bytes()).hexdigest(),
    }


def test_a_mapped_selection_builds_from_a_registry_on_another_taxonomy(repo, tmp_path):  # noqa: F811
    other = Pin(name="mermaid-benthic", version="20261201-2222222", manifest_sha256="e" * 64)
    fake, selection, _, _ = _mapped_selection(
        repo, tmp_path, {"s1": {"a": "a.jpg"}}, registry_taxonomy=other
    )

    assert run_build(fake, tmp_path, selection) == 0


def _curate_files(repo: Path, overrides: pd.DataFrame) -> dict[str, str]:  # noqa: F811
    pd.DataFrame({"image_id": ["c"], "reason": ["exact"]}).to_parquet(repo / "blacklist.parquet")
    overrides.to_parquet(repo / "overrides.parquet")
    return {"overrides": "overrides.parquet", "blacklist": "blacklist.parquet"}


def test_curated_build_replaces_overridden_points_and_drops_blacklisted_images(
    repo,  # noqa: F811
    tmp_path,
):
    overrides = pd.DataFrame(
        {
            "image_id": ["b", "b", "z"],
            "row": [7, 8, 3],
            "col": [6, 6, 3],
            "coralnet_id": [1, 1, 1],
        }
    )
    keys = {"s1": {"a": "a.jpg", "b": "b.jpg"}, "s2": {"c": "c.jpg"}}
    fake, selection, _, _ = _mapped_selection(
        repo, tmp_path, keys, curate=_curate_files(repo, overrides)
    )

    assert run_build(fake, tmp_path, selection) == 0

    built = _built(tmp_path / "stage")
    images = pd.read_parquet(built / "images.parquet")
    points = pd.read_parquet(built / "points.parquet")
    label_counts = pd.read_parquet(built / "stats" / "label_counts.parquet")
    manifest = json.loads((built / "manifest.json").read_bytes())
    assert images["image_id"].tolist() == ["a", "b"]
    assert points[["image_id", "row", "col"]].to_numpy().tolist() == [
        ["a", 1, 2],
        ["b", 7, 6],
        ["b", 8, 6],
    ]
    assert label_counts.to_dict("records") == [
        {"image_id": "a", "label_id": 1, "n": 1},
        {"image_id": "b", "label_id": 1, "n": 2},
    ]
    assert manifest["stats"]["dropped"] == {
        "blacklisted_images": 1,
        "override_images_not_in_raw": 1,
    }


def test_curated_build_records_the_curation_drops_only(repo, tmp_path):  # noqa: F811
    overrides = pd.DataFrame({"image_id": ["z"], "row": [3], "col": [3], "coralnet_id": [1]})
    keys = {"s1": {"a": "a.jpg"}, "s2": {"c": "c.jpg"}}
    fake, selection, _, _ = _mapped_selection(
        repo,
        tmp_path,
        keys,
        curate=_curate_files(repo, overrides),
        part_dropped={"s1": {"a": 1}},
        registry_dropped={"b": 2},
    )

    assert run_build(fake, tmp_path, selection) == 0

    manifest = json.loads((_built(tmp_path / "stage") / "manifest.json").read_bytes())
    assert manifest["stats"]["dropped"] == {
        "blacklisted_images": 1,
        "override_images_not_in_raw": 1,
    }


def test_override_on_an_image_with_a_suffixed_key_is_refused(repo, tmp_path):  # noqa: F811
    overrides = pd.DataFrame({"image_id": ["b"], "row": [7], "col": [6], "coralnet_id": [1]})
    keys = {"s1": {"a": "a.jpg", "b": "s1/b~0a1b2c3d.jpg"}}
    fake, selection, _, _ = _mapped_selection(
        repo, tmp_path, keys, curate=_curate_files(repo, overrides)
    )

    with pytest.raises(ValueError, match="b~0a1b2c3d"):
        run_build(fake, tmp_path, selection)

    assert not (tmp_path / "stage" / DATASET_BUCKET / "datasets").exists()


def _registry(**overrides: Any) -> LabelRegistry:
    """A registry staged with parts s1 and s2, built through the spec model."""
    fields: dict[str, Any] = {
        "schema_version": 1,
        "ingest_id": "20261207-aaaaaaa",
        "family": FAMILY,
        "created_at": datetime(2026, 12, 7, tzinfo=UTC),
        "source": SOURCE,
        "files": {},
        "content_sha256": "a" * 64,
        "etl": {
            "package": "segdata-etl",
            "command": "test",
            "git_sha": "0" * 40,
            "git_dirty": False,
            "uv_lock_sha256": "0" * 64,
        },
        "parts": {"s1": "20261207-1111111", "s2": "20261207-2222222"},
    }
    return LabelRegistry.model_validate({**fields, **overrides})


def _refs(s2: str = "20261207-2222222") -> list[IngestRef]:
    return [
        IngestRef(group="s1", ingest_id="20261207-1111111", sha256="1" * 64),
        IngestRef(group="s2", ingest_id=s2, sha256="2" * 64),
    ]


def test_registry_drops_are_its_seeds_when_the_refs_are_its_parts():
    seed = SeedInfo(pin=TAXONOMY, dropped={"a": 5})

    assert _registry_drops(_registry(seed=seed, dropped={"z": 9}), _refs()) == {"a": 5}


def test_registry_drops_are_its_own_when_it_has_no_seed_and_the_refs_are_its_parts():
    assert _registry_drops(_registry(dropped={"z": 9}), _refs()) == {"z": 9}


def test_registry_drops_are_empty_when_one_ref_differs_from_its_part():
    registry = _registry(dropped={"z": 9})

    assert _registry_drops(registry, _refs(s2="20261207-3333333")) == {}


def test_registry_drops_are_empty_when_the_registry_records_no_parts():
    assert _registry_drops(_registry(parts=None, dropped={"z": 9}), _refs()) == {}
