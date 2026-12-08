"""Tests for ``kedro run --pipelines=pool_seed``: a version split into per-group pool parts plus a label registry."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pytest
import yaml
from kedro_run import unwrapped
from pool.test_stage import FAMILY, stage_spec_part
from s3_fake import FakeS3
from seed_fixtures import (
    DATASET,
    NEW,
    OLD,
    images_table,
    ingest_dirs,
    labels_of,
    points_table,
    pool_root,
    publish_pool,
    read_parquet,
    run_seed,
    stage_source,
    staged_files,
    staged_ref,
    two_group_dense_source,
    two_group_source,
)

from segdata_etl.pool.selection import SelectionConfig, resolve_refs
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused, SchemaValidationError
from segdata_spec.manifest import ImageStore, Pin


def _refusal(
    error_type: type[BaseException], pattern: str, client: FakeS3, tmp_path: Path, pin: Pin, **extra
) -> None:
    """Run ``pool_seed`` on ``pin``; assert it raised ``error_type`` with ``pattern`` in its text."""
    with pytest.raises(Exception) as caught:
        run_seed(client, tmp_path, pin, **extra)
    error = unwrapped(caught.value)
    assert isinstance(error, error_type)
    assert re.search(pattern, str(error))


def _on_day(monkeypatch: pytest.MonkeyPatch, day: int) -> None:
    """Make the pool stage writers read December ``day`` 2026 as now."""
    moment = datetime(2026, 12, day, tzinfo=UTC)

    class _Now(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment

    monkeypatch.setattr("segdata_etl.pool.stage.datetime", _Now)


def test_seed_stages_one_part_per_group_in_version_order_and_a_seeded_registry(repo, tmp_path):
    stage = tmp_path / "stage"
    pin = two_group_source(stage)

    run_seed(FakeS3(), tmp_path, pin)

    s1, s2 = ingest_dirs(stage, "s1"), ingest_dirs(stage, "s2")
    assert [len(s1), len(s2)] == [1, 1]
    s1_images = read_parquet(s1[0] / "images.parquet")
    assert s1_images.column("image_id").to_pylist() == ["c", "a"]
    assert s1_images.column("source_fingerprint").to_pylist() == ['"fp"', '"fp"']
    s1_points = read_parquet(s1[0] / "points.parquet")
    assert s1_points.select(["image_id", "row", "col"]).to_pylist() == [
        {"image_id": "c", "row": 5, "col": 5},
        {"image_id": "a", "row": 3, "col": 4},
        {"image_id": "c", "row": 1, "col": 1},
    ]
    assert read_parquet(s2[0] / "images.parquet").column("image_id").to_pylist() == ["b"]
    part = json.loads((s1[0] / "ingest.json").read_bytes())
    assert part["source"] == {
        "type": "segdata-seed",
        "uri": f"s3://{DATASET_BUCKET}/datasets/{DATASET}/{OLD}/",
        "revision": pin.manifest_sha256,
        "citation": None,
        "license": None,
    }
    assert part["stats"]["dropped"] == {}
    assert part["etl"]["command"] == (
        "kedro run --pipelines=pool_seed --params="
        f"dataset={DATASET},dataset_version={OLD},manifest_sha256={pin.manifest_sha256},"
        f"selection_out=selection.yaml,stage_dir={stage}"
    )
    (registry_dir,) = ingest_dirs(stage, "_labels")
    registry = json.loads((registry_dir / "ingest.json").read_bytes())
    assert registry["seed"] == {
        "pin": {"name": DATASET, "version": OLD, "manifest_sha256": pin.manifest_sha256},
        "dropped": {"blank": 2},
    }
    assert registry["label_mapping"]["sha256"] == "9" * 64
    assert registry["parts"] == {"s1": s1[0].name, "s2": s2[0].name}


def test_seed_stages_the_registry_before_any_part(repo, tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    pin = two_group_source(stage)

    def refuse(*_args, **_kwargs):
        raise RuntimeError("part staging reached")

    monkeypatch.setattr("segdata_etl.pool.stage.spec_stage.stage_part", refuse)

    _refusal(RuntimeError, "part staging reached", FakeS3(), tmp_path, pin)

    assert len(ingest_dirs(stage, "_labels")) == 1
    assert not (pool_root(stage) / "s1").exists()
    assert not (pool_root(stage) / "s2").exists()


def test_seeding_a_version_that_changes_one_group_adds_only_that_groups_part(repo, tmp_path):
    stage = tmp_path / "stage"
    run_seed(FakeS3(), tmp_path, two_group_source(stage))
    (s1_first,) = ingest_dirs(stage, "s1")
    (s2_first,) = ingest_dirs(stage, "s2")
    images = images_table([("c", "s1"), ("b", "s2"), ("a", "s1")])
    points = points_table([("c", 5, 5, 1), ("b", 9, 9, 1), ("a", 3, 4, 1), ("c", 1, 1, 1)])
    second = stage_source(stage, NEW, images, points, dropped={"blank": 2})

    run_seed(FakeS3(), tmp_path, second, selection_out="s.yaml")

    assert ingest_dirs(stage, "s1") == [s1_first]
    (s2_second,) = set(ingest_dirs(stage, "s2")) - {s2_first}
    pinned = yaml.safe_load((repo / "s.yaml").read_text())["pinned"]
    assert pinned == {"s1": s1_first.name, "s2": s2_second.name}
    registries = [
        json.loads((d / "ingest.json").read_bytes()) for d in ingest_dirs(stage, "_labels")
    ]
    assert max(registries, key=lambda r: r["created_at"])["parts"] == pinned


@pytest.mark.parametrize("where", ["staged", "published"])
def test_seeding_a_family_that_holds_an_ingest_part_is_refused_and_stages_nothing(
    repo, tmp_path, where
):
    stage = tmp_path / "stage"
    pin = two_group_source(stage)
    client = FakeS3()
    elsewhere = tmp_path / "elsewhere"
    ref = stage_spec_part(stage if where == "staged" else elsewhere, "s9", ["z"])
    if where == "published":
        publish_pool(client, elsewhere)
    files = staged_files(stage)

    _refusal(PublishRefused, f"s9/{ref.ingest_id}", client, tmp_path, pin)

    assert staged_files(stage) == files


def test_seeding_labels_that_renumber_an_id_refuses_and_stages_nothing(repo, tmp_path):
    stage = tmp_path / "stage"
    run_seed(FakeS3(), tmp_path, two_group_source(stage))
    images = images_table([("d", "s3")])
    points = points_table([("d", 1, 1, 2)])
    second = stage_source(stage, NEW, images, points, labels=labels_of({2: "x"}))
    files = staged_files(stage)

    _refusal(SchemaValidationError, "missing", FakeS3(), tmp_path, second)

    assert staged_files(stage) == files


def test_reseeding_an_older_version_is_refused_and_the_newest_still_reseeds(
    repo, tmp_path, monkeypatch
):
    stage = tmp_path / "stage"
    images = images_table([("c", "s1"), ("b", "s2"), ("a", "s1")])
    points = points_table([("c", 5, 5, 10), ("b", 9, 9, 10), ("a", 3, 4, 10), ("c", 1, 1, 10)])
    old = stage_source(stage, OLD, images, points, labels=labels_of({10: "a"}))
    new = stage_source(stage, NEW, images, points, labels=labels_of({10: "a", 11: "b"}))
    _on_day(monkeypatch, 1)
    run_seed(FakeS3(), tmp_path, old)
    _on_day(monkeypatch, 2)
    run_seed(FakeS3(), tmp_path, new)
    _on_day(monkeypatch, 3)
    files = staged_files(stage)

    _refusal(PublishRefused, "seed oldest first", FakeS3(), tmp_path, old)

    assert staged_files(stage) == files
    run_seed(FakeS3(), tmp_path, new)
    assert staged_files(stage) == files


def test_seeding_an_unknown_family_is_refused_and_stages_nothing(repo, tmp_path):
    stage = tmp_path / "stage"
    pin = two_group_source(stage)
    files = staged_files(stage)

    _refusal(ValueError, "coralnte", FakeS3(), tmp_path, pin, family="coralnte")

    assert staged_files(stage) == files


def test_invalid_group_raises_and_stages_nothing(repo, tmp_path):
    stage = tmp_path / "stage"
    # "z..z" sorts after "s1", so staging group by group would write s1 before failing.
    images = images_table([("a", "s1"), ("b", "z..z")])
    pin = stage_source(stage, OLD, images, points_table([("a", 1, 1, 1)]))
    files = staged_files(stage)

    _refusal(ValueError, r"z\.\.z", FakeS3(), tmp_path, pin)

    assert staged_files(stage) == files


def test_groups_that_differ_only_by_case_raise_and_stage_nothing(repo, tmp_path):
    stage = tmp_path / "stage"
    images = images_table([("a", "ATL"), ("b", "atl")])
    pin = stage_source(stage, OLD, images, points_table([("a", 1, 1, 1)]))
    files = staged_files(stage)

    _refusal(ValueError, r"\['ATL', 'atl'\]", FakeS3(), tmp_path, pin)

    assert staged_files(stage) == files


def test_a_reseed_group_that_differs_only_by_case_from_a_seeded_group_stages_nothing(
    repo, tmp_path, monkeypatch
):
    stage = tmp_path / "stage"
    points = points_table([("a", 1, 1, 1)])
    old = stage_source(stage, OLD, images_table([("a", "ATL")]), points)
    new = stage_source(stage, NEW, images_table([("a", "atl")]), points)
    _on_day(monkeypatch, 1)
    run_seed(FakeS3(), tmp_path, old)
    _on_day(monkeypatch, 2)
    files = staged_files(stage)

    _refusal(ValueError, r"\('ATL', 'atl'\)", FakeS3(), tmp_path, new)

    assert staged_files(stage) == files


def test_uppercase_groups_are_seeded_and_pinned_with_their_case(repo, tmp_path):
    stage = tmp_path / "stage"
    images = images_table([("c", "ATL"), ("b", "PAC_USA")])
    pin = stage_source(stage, OLD, images, points_table([("c", 5, 5, 1), ("b", 1, 1, 1)]))

    run_seed(FakeS3(), tmp_path, pin)

    pool = stage / DATASET_BUCKET / "pool" / FAMILY
    assert sorted(p.name for p in pool.iterdir() if p.name != "_labels") == ["ATL", "PAC_USA"]
    config = SelectionConfig.model_validate(yaml.safe_load((repo / "selection.yaml").read_text()))
    assert config.pinned is not None
    assert sorted(config.pinned) == ["ATL", "PAC_USA"]


def test_a_point_on_an_image_outside_the_version_is_refused(repo, tmp_path):
    stage = tmp_path / "stage"
    images = images_table([("a", "s1")])
    points = points_table([("a", 1, 1, 1), ("ghost", 2, 2, 1)])
    pin = stage_source(stage, OLD, images, points)

    _refusal(SchemaValidationError, r"\['ghost'\]", FakeS3(), tmp_path, pin)


def test_store_outside_images_without_family_is_refused(repo, tmp_path):
    stage = tmp_path / "stage"
    store = ImageStore(bucket="external", prefix="catlin/", owner="external")
    images = images_table([("a", "s1")])
    pin = stage_source(stage, OLD, images, points_table([("a", 1, 1, 1)]), store=store)
    files = staged_files(stage)

    _refusal(ValueError, "pass --params family=<family>", FakeS3(), tmp_path, pin)

    assert staged_files(stage) == files


def test_store_outside_images_with_a_family_param_seeds_that_family(repo, tmp_path):
    stage = tmp_path / "stage"
    store = ImageStore(bucket="external", prefix="catlin/", owner="external")
    images = images_table([("a", "s1")])
    pin = stage_source(stage, OLD, images, points_table([("a", 1, 1, 1)]), store=store)

    run_seed(FakeS3(), tmp_path, pin, family=FAMILY)

    assert len(ingest_dirs(stage, "s1")) == 1


def test_selection_out_resolves_back_to_the_seeded_refs(repo, tmp_path):
    stage = tmp_path / "stage"
    pin = two_group_source(stage)

    run_seed(FakeS3(), tmp_path, pin)

    fake = FakeS3()
    publish_pool(fake, stage)
    config = SelectionConfig.model_validate(yaml.safe_load((repo / "selection.yaml").read_text()))
    (s1,), (s2,), (labels,) = (ingest_dirs(stage, g) for g in ("s1", "s2", "_labels"))
    assert resolve_refs(config, fake, set()) == [
        staged_ref(stage, "s1", s1),
        staged_ref(stage, "s2", s2),
    ]
    assert config.policy == "pinned"
    assert config.labels_ingest == labels.name
    assert config.source.model_dump() == {
        "type": "coralnet-scrape",
        "citation": "cite",
        "license": "CC0",
    }
    assert (config.dataset, config.family, config.kind) == (DATASET, FAMILY, "points")


def test_a_dense_version_seeds_parts_of_images_and_label_counts_and_a_taxonomy_registry(
    repo, tmp_path
):
    stage = tmp_path / "stage"
    pin = two_group_dense_source(stage)

    run_seed(FakeS3(), tmp_path, pin)

    (s1,), (s2,) = ingest_dirs(stage, "s1"), ingest_dirs(stage, "s2")
    part = json.loads((s1 / "ingest.json").read_bytes())
    assert (part["kind"], sorted(part["files"])) == (
        "dense",
        ["images.parquet", "stats/label_counts.parquet"],
    )
    assert read_parquet(s1 / "images.parquet").column("mask_key").to_pylist() == [
        "c_mask.png",
        "a_mask.png",
    ]
    assert read_parquet(s1 / "stats" / "label_counts.parquet").to_pylist() == [
        {"image_id": "a", "label_id": 1, "n": 4},
        {"image_id": "c", "label_id": 1, "n": 7},
    ]
    assert read_parquet(s2 / "stats" / "label_counts.parquet").to_pylist() == [
        {"image_id": "b", "label_id": 1, "n": 2},
    ]
    (registry_dir,) = ingest_dirs(stage, "_labels")
    registry = json.loads((registry_dir / "ingest.json").read_bytes())
    assert registry["taxonomy"] == {
        "name": "mermaid-benthic",
        "version": "20261101-1111111",
        "manifest_sha256": "7" * 64,
    }


def _two_seeds(tmp_path: Path, first: pa.Table, second: pa.Table, family: str) -> Pin:
    """Seed ``first`` as OLD, stage ``second`` as NEW; return NEW's pin."""
    stage = tmp_path / "stage"
    images = images_table([("a", "s1")])
    points = points_table([("a", 1, 1, 10)])
    old = stage_source(stage, OLD, images, points, labels=first)
    run_seed(FakeS3(), tmp_path, old, family=family)
    return stage_source(stage, NEW, images, points, labels=second)


def test_coralnet_seed_accepts_an_added_label_id_below_the_earlier_maximum(repo, tmp_path):
    new = _two_seeds(tmp_path, labels_of({10: "a"}), labels_of({3: "b", 10: "a"}), "coralnet")

    run_seed(FakeS3(), tmp_path, new, family="coralnet")


def test_an_external_dataset_family_seed_accepts_an_added_label_id_below_the_maximum(
    repo, tmp_path
):
    new = _two_seeds(tmp_path, labels_of({10: "a"}), labels_of({3: "b", 10: "a"}), "ucsd_mosaics")

    run_seed(FakeS3(), tmp_path, new, family="ucsd_mosaics")


def test_a_family_without_external_ids_refuses_an_added_label_id_below_the_maximum(repo, tmp_path):
    new = _two_seeds(tmp_path, labels_of({10: "a"}), labels_of({3: "b", 10: "a"}), "mermaid")

    _refusal(SchemaValidationError, "3", FakeS3(), tmp_path, new, family="mermaid")


def test_mermaid_seed_accepts_a_renamed_benthic_attribute(repo, tmp_path):
    def labels(attribute: str) -> pa.Table:
        table = labels_of({10: "a"})
        index = table.schema.get_field_index("mermaid_benthic_attribute")
        return table.set_column(index, "mermaid_benthic_attribute", pa.array([attribute]))

    new = _two_seeds(tmp_path, labels("Acropora"), labels("Acropora renamed"), "mermaid")

    run_seed(FakeS3(), tmp_path, new, family="mermaid")
