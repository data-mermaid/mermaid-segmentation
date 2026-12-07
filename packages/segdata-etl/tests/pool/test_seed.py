"""Tests for ``segdata pool seed``: a version split into per-group pool parts plus a label registry."""

from __future__ import annotations

import hashlib
import io
import json
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from s3_fake import FakeS3, crc64nvme, md5_hex

from pool.test_stage import FAMILY, REPO, STORE, labels_table, part_tables, stage_spec_part
from segdata_etl import cli
from segdata_etl.pool.selection import SelectionConfig, resolve_selection
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused, SchemaValidationError
from segdata_spec.manifest import ImageStore, IngestRef, LabelMapping, Pin, SourceInfo
from segdata_spec.schema import DatasetTables, count_labels
from segdata_spec.stage import stage_dataset

DATASET = "coralnet-raw"
OLD = "20261101-1111111"
NEW = "20261102-2222222"
MAPPING = LabelMapping(source="identity", sha256="9" * 64, n_labels=1, n_mapped=0)
VERSION_SOURCE = SourceInfo(
    type="coralnet-scrape", uri="s3://src/", revision="r1", citation="cite", license="CC0"
)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A clean, pushed repo root, with the selection files under it tracked."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_bytes(b"lock")
    monkeypatch.setattr("segdata_spec.git.find_repo_root", lambda _start: root)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _: REPO.git)
    monkeypatch.setattr("segdata_spec.git.is_tracked", lambda _root, _path: True)
    return root


def images_table(rows: list[tuple[str, str]]) -> pa.Table:
    """Images with one ``(image_id, group)`` row each, in the order given."""
    return pa.concat_tables(
        [part_tables(group, [image_id])["images.parquet"] for image_id, group in rows]
    )


def points_table(rows: list[tuple[str, int, int, int]]) -> pa.Table:
    """Points with one ``(image_id, row, col, label_id)`` row each, in the order given."""
    image_ids, rs, cs, label_ids = (list(column) for column in zip(*rows, strict=True))
    return pa.table(
        {
            "image_id": image_ids,
            "row": pa.array(rs, pa.int32()),
            "col": pa.array(cs, pa.int32()),
            "label_id": pa.array(label_ids, pa.int32()),
            "annotator": ["default"] * len(rows),
        }
    )


def mask_bytes(image_id: str) -> bytes:
    """The bytes of image ``image_id``'s mask in the image store."""
    return f"mask {image_id}".encode()


def dense_images_table(rows: list[tuple[str, str]]) -> pa.Table:
    """Images with one ``(image_id, group)`` row each and a mask ``<image_id>_mask.png`` each."""
    images = images_table(rows)
    masks = [mask_bytes(image_id) for image_id, _ in rows]
    columns = {
        "mask_key": pa.array([f"{image_id}_mask.png" for image_id, _ in rows]),
        "mask_etag": pa.array([md5_hex(m) for m in masks]),
        "mask_size": pa.array([len(m) for m in masks], pa.int64()),
        "mask_crc64nvme": pa.array([crc64nvme(m) for m in masks]),
    }
    for name, column in columns.items():
        images = images.set_column(images.schema.get_field_index(name), name, column)
    return images


def label_counts_table(rows: list[tuple[str, int, int]]) -> pa.Table:
    """Label counts with one ``(image_id, label_id, n)`` row each, in the order given."""
    image_ids, label_ids, ns = (list(column) for column in zip(*rows, strict=True))
    return pa.table(
        {
            "image_id": image_ids,
            "label_id": pa.array(label_ids, pa.int32()),
            "n": pa.array(ns, pa.int64()),
        }
    )


def labels_of(names: dict[int, str]) -> pa.Table:
    n = len(names)
    return pa.table(
        {
            "label_id": pa.array(list(names), pa.int32()),
            "name": list(names.values()),
            "mermaid_benthic_attribute_id": pa.nulls(n, pa.string()),
            "mermaid_benthic_attribute": pa.nulls(n, pa.string()),
            "mermaid_growth_form": pa.nulls(n, pa.string()),
            "mapping_source": ["identity"] * n,
        }
    )


def stage_source(
    stage: Path,
    version: str,
    images: pa.Table,
    points: pa.Table,
    *,
    labels: pa.Table | None = None,
    store: ImageStore = STORE,
    dropped: dict[str, int] | None = None,
    label_mapping: LabelMapping = MAPPING,
) -> Pin:
    """Stage a v1 points version of ``coralnet-raw`` and return its pin."""
    _, sha = stage_dataset(
        stage,
        parent_dirs=(),
        bucket=DATASET_BUCKET,
        dataset=DATASET,
        version=version,
        kind="points",
        tables=DatasetTables(
            images=images,
            points=points,
            labels=labels_table() if labels is None else labels,
            label_counts=count_labels(points),
        ),
        image_store=store,
        etl_package="segdata-etl",
        etl_command="test",
        source=VERSION_SOURCE,
        label_mapping=label_mapping,
        dropped=dropped,
        repo=REPO,
    )
    return Pin(name=DATASET, version=version, manifest_sha256=sha)


TAXONOMY = Pin(name="mermaid-benthic", version="20261101-1111111", manifest_sha256="7" * 64)


def stage_dense_source(stage: Path, version: str, images: pa.Table, label_counts: pa.Table) -> Pin:
    """Stage a v1 dense version of ``coralnet-raw`` pinning ``TAXONOMY`` and return its pin."""
    _, sha = stage_dataset(
        stage,
        parent_dirs=(),
        bucket=DATASET_BUCKET,
        dataset=DATASET,
        version=version,
        kind="dense",
        tables=DatasetTables(images=images, labels=labels_table(), label_counts=label_counts),
        image_store=STORE,
        etl_package="segdata-etl",
        etl_command="test",
        source=VERSION_SOURCE,
        label_mapping=MAPPING,
        taxonomy=TAXONOMY,
        repo=REPO,
    )
    return Pin(name=DATASET, version=version, manifest_sha256=sha)


def run_cli(client: FakeS3, argv: list[str]) -> int:
    args = cli.build_parser().parse_args(argv)
    return int(args.run(args, client))


def run_seed(client: FakeS3, tmp_path: Path, pin: Pin, *extra: str) -> int:
    return run_cli(
        client,
        [
            "pool",
            "seed",
            "--dataset",
            pin.name,
            "--version",
            pin.version,
            "--manifest-sha256",
            pin.manifest_sha256,
            "--stage-dir",
            str(tmp_path / "stage"),
            "--cache-dir",
            str(tmp_path / "cache"),
            *extra,
        ],
    )


def pool_root(stage: Path) -> Path:
    return stage / DATASET_BUCKET / "pool" / FAMILY


def ingest_dirs(stage: Path, group: str) -> list[Path]:
    return sorted(p for p in (pool_root(stage) / group).iterdir() if p.is_dir())


def read_parquet(path: Path) -> pa.Table:
    return pq.read_table(io.BytesIO(path.read_bytes()))


def staged_ref(stage: Path, group: str, ingest_dir: Path) -> IngestRef:
    data = (ingest_dir / "ingest.json").read_bytes()
    return IngestRef(
        group=group, ingest_id=ingest_dir.name, sha256=hashlib.sha256(data).hexdigest()
    )


def publish_pool(client: FakeS3, stage: Path) -> None:
    """Put every staged pool file into ``client`` at its key, as ``promote --pool`` would."""
    root = stage / DATASET_BUCKET
    for path in sorted((root / "pool").rglob("*")):
        if path.is_file():
            client.put(DATASET_BUCKET, path.relative_to(root).as_posix(), path.read_bytes())


def staged_files(stage: Path) -> list[Path]:
    return sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file())


def two_group_source(stage: Path) -> Pin:
    images = images_table([("c", "s1"), ("b", "s2"), ("a", "s1")])
    points = points_table([("c", 5, 5, 1), ("b", 1, 1, 1), ("a", 3, 4, 1), ("c", 1, 1, 1)])
    return stage_source(stage, OLD, images, points, dropped={"blank": 2})


def test_seed_stages_one_part_per_group_in_version_order_and_a_seeded_registry(repo, tmp_path):
    stage = tmp_path / "stage"
    pin = two_group_source(stage)

    assert run_seed(FakeS3(), tmp_path, pin) == 0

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

    with pytest.raises(RuntimeError, match="part staging reached"):
        run_seed(FakeS3(), tmp_path, pin)

    assert len(ingest_dirs(stage, "_labels")) == 1
    assert not (pool_root(stage) / "s1").exists()
    assert not (pool_root(stage) / "s2").exists()


def test_seeding_a_version_that_changes_one_group_adds_only_that_groups_part(repo, tmp_path):
    stage = tmp_path / "stage"
    assert run_seed(FakeS3(), tmp_path, two_group_source(stage)) == 0
    (s1_first,) = ingest_dirs(stage, "s1")
    (s2_first,) = ingest_dirs(stage, "s2")
    images = images_table([("c", "s1"), ("b", "s2"), ("a", "s1")])
    points = points_table([("c", 5, 5, 1), ("b", 9, 9, 1), ("a", 3, 4, 1), ("c", 1, 1, 1)])
    second = stage_source(stage, NEW, images, points, dropped={"blank": 2})

    assert run_seed(FakeS3(), tmp_path, second, "--selection-out", str(tmp_path / "s.yaml")) == 0

    assert ingest_dirs(stage, "s1") == [s1_first]
    (s2_second,) = set(ingest_dirs(stage, "s2")) - {s2_first}
    pinned = yaml.safe_load((tmp_path / "s.yaml").read_text())["pinned"]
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

    with pytest.raises(PublishRefused, match=f"s9/{ref.ingest_id}"):
        run_seed(client, tmp_path, pin)

    assert staged_files(stage) == files


def test_seeding_labels_that_renumber_an_id_refuses_and_stages_nothing(repo, tmp_path):
    stage = tmp_path / "stage"
    assert run_seed(FakeS3(), tmp_path, two_group_source(stage)) == 0
    images = images_table([("d", "s3")])
    points = points_table([("d", 1, 1, 2)])
    second = stage_source(stage, NEW, images, points, labels=labels_of({2: "x"}))
    files = staged_files(stage)

    with pytest.raises(SchemaValidationError, match="missing"):
        run_seed(FakeS3(), tmp_path, second)

    assert staged_files(stage) == files


def _on_day(monkeypatch: pytest.MonkeyPatch, day: int) -> None:
    """Make the seed and the pool stage writers read December ``day`` 2026 as now."""
    moment = datetime(2026, 12, day, tzinfo=UTC)

    class _Now(datetime):
        @classmethod
        def now(cls, tz=None):
            return moment

    monkeypatch.setattr("segdata_etl.pool.stage.datetime", _Now)


def test_reseeding_an_older_version_is_refused_and_the_newest_still_reseeds(
    repo, tmp_path, monkeypatch
):
    stage = tmp_path / "stage"
    images = images_table([("c", "s1"), ("b", "s2"), ("a", "s1")])
    points = points_table([("c", 5, 5, 10), ("b", 9, 9, 10), ("a", 3, 4, 10), ("c", 1, 1, 10)])
    old = stage_source(stage, OLD, images, points, labels=labels_of({10: "a"}))
    new = stage_source(stage, NEW, images, points, labels=labels_of({10: "a", 11: "b"}))
    _on_day(monkeypatch, 1)
    assert run_seed(FakeS3(), tmp_path, old) == 0
    _on_day(monkeypatch, 2)
    assert run_seed(FakeS3(), tmp_path, new) == 0
    _on_day(monkeypatch, 3)
    files = staged_files(stage)

    with pytest.raises(PublishRefused, match="seed oldest first"):
        run_seed(FakeS3(), tmp_path, old)

    assert staged_files(stage) == files
    assert run_seed(FakeS3(), tmp_path, new) == 0
    assert staged_files(stage) == files


def test_seeding_an_unknown_family_is_refused_and_stages_nothing(repo, tmp_path):
    stage = tmp_path / "stage"
    pin = two_group_source(stage)
    files = staged_files(stage)

    with pytest.raises(ValueError, match="coralnte"):
        run_seed(FakeS3(), tmp_path, pin, "--family", "coralnte")

    assert staged_files(stage) == files


def test_dry_run_lists_every_group_and_stages_nothing(repo, tmp_path, capsys):
    stage = tmp_path / "stage"
    pin = two_group_source(stage)
    files = staged_files(stage)

    assert run_seed(FakeS3(), tmp_path, pin, "--dry-run") == 0

    assert capsys.readouterr().out.splitlines() == ["s1", "s2"]
    assert staged_files(stage) == files


def test_dry_run_with_an_invalid_group_exits_non_zero_and_stages_nothing(repo, tmp_path, capsys):
    stage = tmp_path / "stage"
    images = images_table([("a", "s1"), ("b", "_s2")])
    pin = stage_source(stage, OLD, images, points_table([("a", 1, 1, 1)]))
    files = staged_files(stage)

    assert run_seed(FakeS3(), tmp_path, pin, "--dry-run") == 1

    assert capsys.readouterr().out.splitlines() == ["_s2 (invalid key segment)", "s1"]
    assert staged_files(stage) == files


def test_invalid_group_outside_a_dry_run_raises_and_stages_nothing(repo, tmp_path):
    stage = tmp_path / "stage"
    # "z..z" sorts after "s1", so staging group by group would write s1 before failing.
    images = images_table([("a", "s1"), ("b", "z..z")])
    pin = stage_source(stage, OLD, images, points_table([("a", 1, 1, 1)]))
    files = staged_files(stage)

    with pytest.raises(ValueError, match=r"z\.\.z"):
        run_seed(FakeS3(), tmp_path, pin)

    assert staged_files(stage) == files


def test_groups_that_differ_only_by_case_raise_and_stage_nothing(repo, tmp_path):
    stage = tmp_path / "stage"
    images = images_table([("a", "ATL"), ("b", "atl")])
    pin = stage_source(stage, OLD, images, points_table([("a", 1, 1, 1)]))
    files = staged_files(stage)

    with pytest.raises(ValueError, match=r"\['ATL', 'atl'\]"):
        run_seed(FakeS3(), tmp_path, pin)

    assert staged_files(stage) == files


def test_a_reseed_group_that_differs_only_by_case_from_a_seeded_group_stages_nothing(
    repo, tmp_path, monkeypatch
):
    stage = tmp_path / "stage"
    points = points_table([("a", 1, 1, 1)])
    old = stage_source(stage, OLD, images_table([("a", "ATL")]), points)
    new = stage_source(stage, NEW, images_table([("a", "atl")]), points)
    _on_day(monkeypatch, 1)
    assert run_seed(FakeS3(), tmp_path, old) == 0
    _on_day(monkeypatch, 2)
    files = staged_files(stage)

    with pytest.raises(ValueError, match=r"\('ATL', 'atl'\)"):
        run_seed(FakeS3(), tmp_path, new)

    assert staged_files(stage) == files


def test_uppercase_groups_are_seeded_and_pinned_with_their_case(repo, tmp_path):
    stage = tmp_path / "stage"
    images = images_table([("c", "ATL"), ("b", "PAC_USA")])
    pin = stage_source(stage, OLD, images, points_table([("c", 5, 5, 1), ("b", 1, 1, 1)]))
    out = tmp_path / "selection.yaml"

    assert run_seed(FakeS3(), tmp_path, pin, "--selection-out", str(out)) == 0

    pool = stage / DATASET_BUCKET / "pool" / FAMILY
    assert sorted(p.name for p in pool.iterdir() if p.name != "_labels") == ["ATL", "PAC_USA"]
    config = SelectionConfig.model_validate(yaml.safe_load(out.read_text()))
    assert config.pinned is not None
    assert sorted(config.pinned) == ["ATL", "PAC_USA"]


def test_a_point_on_an_image_outside_the_version_is_refused_even_in_a_dry_run(repo, tmp_path):
    stage = tmp_path / "stage"
    images = images_table([("a", "s1")])
    points = points_table([("a", 1, 1, 1), ("ghost", 2, 2, 1)])
    pin = stage_source(stage, OLD, images, points)

    with pytest.raises(SchemaValidationError, match=r"\['ghost'\]"):
        run_seed(FakeS3(), tmp_path, pin, "--dry-run")


def test_store_outside_images_without_family_is_refused(repo, tmp_path):
    stage = tmp_path / "stage"
    store = ImageStore(bucket="external", prefix="catlin/", owner="external")
    images = images_table([("a", "s1")])
    pin = stage_source(stage, OLD, images, points_table([("a", 1, 1, 1)]), store=store)
    files = staged_files(stage)

    with pytest.raises(ValueError, match="pass --family"):
        run_seed(FakeS3(), tmp_path, pin)

    assert staged_files(stage) == files


def test_selection_out_resolves_back_to_the_seeded_refs(repo, tmp_path):
    stage = tmp_path / "stage"
    pin = two_group_source(stage)
    out = tmp_path / "selection.yaml"

    assert run_seed(FakeS3(), tmp_path, pin, "--selection-out", str(out)) == 0

    fake = FakeS3()
    publish_pool(fake, stage)
    config = SelectionConfig.model_validate(yaml.safe_load(out.read_text()))
    (s1,), (s2,), (labels,) = (ingest_dirs(stage, g) for g in ("s1", "s2", "_labels"))
    assert resolve_selection(config, fake, tmp_path) == [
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


def two_group_dense_source(stage: Path) -> Pin:
    images = dense_images_table([("c", "s1"), ("b", "s2"), ("a", "s1")])
    counts = label_counts_table([("a", 1, 4), ("b", 1, 2), ("c", 1, 7)])
    return stage_dense_source(stage, OLD, images, counts)


def test_a_dense_version_seeds_parts_of_images_and_label_counts_and_a_taxonomy_registry(
    repo, tmp_path
):
    stage = tmp_path / "stage"
    pin = two_group_dense_source(stage)

    assert run_seed(FakeS3(), tmp_path, pin) == 0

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


def _two_seeds(tmp_path: Path, first: pa.Table, second: pa.Table, family: str) -> tuple[Path, Pin]:
    """Seed ``first`` as OLD, stage ``second`` as NEW; return the stage dir and NEW's pin."""
    stage = tmp_path / "stage"
    images = images_table([("a", "s1")])
    points = points_table([("a", 1, 1, 10)])
    old = stage_source(stage, OLD, images, points, labels=first)
    assert run_seed(FakeS3(), tmp_path, old, "--family", family) == 0
    return stage, stage_source(stage, NEW, images, points, labels=second)


def test_coralnet_seed_accepts_an_added_label_id_below_the_earlier_maximum(repo, tmp_path):
    _, new = _two_seeds(tmp_path, labels_of({10: "a"}), labels_of({3: "b", 10: "a"}), "coralnet")

    assert run_seed(FakeS3(), tmp_path, new, "--family", "coralnet") == 0


def test_an_external_dataset_family_seed_accepts_an_added_label_id_below_the_maximum(
    repo, tmp_path
):
    _, new = _two_seeds(
        tmp_path, labels_of({10: "a"}), labels_of({3: "b", 10: "a"}), "ucsd_mosaics"
    )

    assert run_seed(FakeS3(), tmp_path, new, "--family", "ucsd_mosaics") == 0


def test_a_family_without_external_ids_refuses_an_added_label_id_below_the_maximum(repo, tmp_path):
    _, new = _two_seeds(tmp_path, labels_of({10: "a"}), labels_of({3: "b", 10: "a"}), "mermaid")

    with pytest.raises(SchemaValidationError, match="3"):
        run_seed(FakeS3(), tmp_path, new, "--family", "mermaid")


def test_mermaid_seed_accepts_a_renamed_benthic_attribute(repo, tmp_path):
    def labels(attribute: str) -> pa.Table:
        table = labels_of({10: "a"})
        index = table.schema.get_field_index("mermaid_benthic_attribute")
        return table.set_column(index, "mermaid_benthic_attribute", pa.array([attribute]))

    _, new = _two_seeds(tmp_path, labels("Acropora"), labels("Acropora renamed"), "mermaid")

    assert run_seed(FakeS3(), tmp_path, new, "--family", "mermaid") == 0
