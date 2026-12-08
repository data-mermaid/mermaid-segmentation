"""Tests for ``segdata_etl.pool.stage``: the family snapshot, the reuse plans and the latest ingests."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pytest
from s3_fake import FakeS3, crc64nvme, md5_hex

from segdata_etl.pool.stage import (
    FamilySnapshot,
    GroupSnapshot,
    PartPlan,
    check_labels,
    family_snapshot,
    latest_ingests,
    plan_part,
    plan_registry,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import ObjectExists, SchemaValidationError
from segdata_spec.git import GitState, Publishable
from segdata_spec.manifest import (
    EtlInfo,
    FileEntry,
    ImageStore,
    IngestRef,
    LabelMapping,
    Pin,
    SourceInfo,
    dump_manifest,
)
from segdata_spec.pool import IngestPart, LabelRegistry, PartStats, SeedInfo
from segdata_spec.stage import stage_part
from segdata_spec.stage import stage_registry as spec_stage_registry

FAMILY = "coralnet"
STORE = ImageStore(bucket=DATASET_BUCKET, prefix="images/coralnet/", owner="segdata")
SOURCE = SourceInfo(type="test", uri="s3://src/", revision="r1")
REPO = Publishable(
    git=GitState(sha="abcdef1234567", dirty=False, pushed=True), uv_lock_sha256="0" * 64
)
ETL = EtlInfo(
    package="segdata-etl",
    command="kedro run --pipelines=pool_seed",
    git_sha="abcdef1234567",
    git_dirty=False,
    uv_lock_sha256="0" * 64,
)


def image_bytes(image_id: str) -> bytes:
    """The bytes of image ``image_id`` in the image store."""
    return f"image {image_id}".encode()


def part_tables(group: str, image_ids: list[str]) -> dict[str, pa.Table]:
    """The images and points tables of one group's part, one point per image."""
    blobs = [image_bytes(i) for i in image_ids]
    n = len(image_ids)
    images = pa.table(
        {
            "image_id": image_ids,
            "key": [f"{i}.jpg" for i in image_ids],
            "etag": [md5_hex(b) for b in blobs],
            "size": [len(b) for b in blobs],
            "crc64nvme": [crc64nvme(b) for b in blobs],
            "media_type": ["image/jpeg"] * n,
            "width": [8] * n,
            "height": [8] * n,
            "group": [group] * n,
            "mask_key": pa.nulls(n, pa.string()),
            "mask_etag": pa.nulls(n, pa.string()),
            "mask_size": pa.nulls(n, pa.int64()),
            "mask_crc64nvme": pa.nulls(n, pa.string()),
            "source_fingerprint": ['"fp"'] * n,
            "source_name": pa.nulls(n, pa.string()),
            "attrs": [json.dumps({})] * n,
        }
    )
    points = pa.table(
        {
            "image_id": image_ids,
            "row": [1] * n,
            "col": [2] * n,
            "label_id": [1] * n,
            "annotator": ["default"] * n,
        }
    )
    return {"images.parquet": images, "points.parquet": points}


def labels_table(names: dict[int, str] | None = None) -> pa.Table:
    """A label table of ``names`` by label id; one label ``x`` by default."""
    names = names or {1: "x"}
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


def stage_spec_part(
    stage: Path, group: str, image_ids: list[str], created_at: datetime | None = None
) -> IngestRef:
    """Stage a part with the spec writer, bypassing the ETL dedupe; ``created_at`` defaults to now."""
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
        created_at=created_at or datetime.now(UTC),
        repo=REPO,
    )
    return ref


def _held_part(
    root: Path,
    tables: dict[str, pa.Table],
    created_at: datetime,
    *,
    dropped: dict[str, int] | None = None,
) -> tuple[IngestPart, str]:
    """Stage a points part of group s1 under ``root`` with the spec writer; return it and its sha256."""
    part, ref = stage_part(
        root,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        group="s1",
        kind="points",
        part_tables=tables,
        image_store=STORE,
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        dropped=dropped,
        created_at=created_at,
        repo=REPO,
    )
    return part, ref.sha256


def _snapshot(
    parts: dict[str, GroupSnapshot] | None = None,
    registry: tuple[LabelRegistry, str] | None = None,
    registry_ids: frozenset[str] = frozenset(),
    previous: pa.Table | None = None,
) -> FamilySnapshot:
    return FamilySnapshot(
        family=FAMILY,
        parts={} if parts is None else parts,
        registry=registry,
        registry_ids=registry_ids,
        previous_labels=previous,
    )


def _group(newest: tuple[IngestPart, str], *older: IngestPart) -> dict[str, GroupSnapshot]:
    taken = frozenset({newest[0].ingest_id, *(part.ingest_id for part in older)})
    return {newest[0].group: GroupSnapshot(newest=newest, taken=taken)}


def _plan(
    snapshot: FamilySnapshot,
    tables: dict[str, pa.Table],
    now: datetime,
    *,
    kind: Literal["points", "dense"] = "points",
    image_store: ImageStore = STORE,
    dropped: dict[str, int] | None = None,
) -> PartPlan:
    return plan_part(
        snapshot,
        group="s1",
        kind=kind,
        part_tables=tables,
        image_store=image_store,
        dropped={} if dropped is None else dropped,
        now=now,
    )


def test_a_part_with_the_newest_parts_content_kind_and_store_reuses_it(tmp_path: Path):
    tables = part_tables("s1", ["a", "b"])
    held, sha = _held_part(tmp_path, tables, datetime(2026, 12, 1, tzinfo=UTC))

    plan = _plan(_snapshot(_group((held, sha))), tables, datetime(2026, 12, 5, tzinfo=UTC))

    assert plan.reused == IngestRef(group="s1", ingest_id=held.ingest_id, sha256=sha)
    assert (plan.ingest_id, plan.created_at) == (held.ingest_id, datetime(2026, 12, 1, tzinfo=UTC))


def test_a_part_matching_only_an_older_part_is_planned_anew_at_now(tmp_path: Path):
    tables = part_tables("s1", ["a"])
    older, _ = _held_part(tmp_path, tables, datetime(2026, 12, 1, tzinfo=UTC))
    newest = _held_part(tmp_path, part_tables("s1", ["a", "b"]), datetime(2026, 12, 2, tzinfo=UTC))
    now = datetime(2026, 12, 3, 9, tzinfo=UTC)

    plan = _plan(_snapshot(_group(newest, older)), tables, now)

    assert plan.reused is None
    assert plan.ingest_id == "20261203-" + older.ingest_id.split("-")[1]
    assert plan.created_at == now


MOVED = ImageStore(bucket=DATASET_BUCKET, prefix="images/coralnet-moved/", owner="segdata")


@pytest.mark.parametrize(
    "change",
    [{"kind": "dense"}, {"image_store": MOVED}, {"dropped": {"corrupt": 4}}],
    ids=["kind", "image-store", "dropped"],
)
def test_a_part_differing_from_the_newest_in_kind_store_or_drops_is_planned_anew(
    tmp_path: Path, change: dict[str, Any]
):
    tables = part_tables("s1", ["a"])
    held = _held_part(tmp_path, tables, datetime(2026, 12, 1, tzinfo=UTC), dropped={"corrupt": 1})

    plan = _plan(
        _snapshot(_group(held)),
        tables,
        datetime(2026, 12, 2, tzinfo=UTC),
        **{"dropped": {"corrupt": 1}, **change},
    )

    assert plan.reused is None
    assert plan.ingest_id.startswith("20261202-")


def test_a_new_part_whose_ingest_id_is_taken_is_refused(tmp_path: Path):
    tables = part_tables("s1", ["a"])
    first, _ = _held_part(tmp_path, tables, datetime(2026, 12, 1, 8, tzinfo=UTC))
    newest = _held_part(
        tmp_path, part_tables("s1", ["a", "b"]), datetime(2026, 12, 1, 9, tzinfo=UTC)
    )

    with pytest.raises(ObjectExists, match=f"s1/: ingest_id {first.ingest_id} is already held"):
        _plan(_snapshot(_group(newest, first)), tables, datetime(2026, 12, 1, 10, tzinfo=UTC))


REGISTRY_CONTENT: dict[str, Any] = {
    "labels": labels_table(),
    "label_mapping": LabelMapping(source="identity", sha256="9" * 64, n_labels=1, n_mapped=0),
    "seed": SeedInfo(
        pin=Pin(name="coralnet-raw", version="20261101-1111111", manifest_sha256="e" * 64),
        dropped={"blank": 2},
    ),
    "taxonomy": Pin(name="mermaid-benthic", version="20261101-2222222", manifest_sha256="f" * 64),
    "parts": {"s1": "20261101-aaaaaaa"},
    "dropped": {"corrupt": 1},
}


def _held_registry(root: Path, created_at: datetime, **content: Any) -> tuple[LabelRegistry, str]:
    """Stage a registry of ``REGISTRY_CONTENT``, updated by ``content``, with the spec writer."""
    return spec_stage_registry(
        root,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        created_at=created_at,
        repo=REPO,
        **{**REGISTRY_CONTENT, **content},
    )


def test_a_registry_with_the_newest_registrys_content_reuses_it(tmp_path: Path):
    newest = _held_registry(tmp_path, datetime(2026, 12, 1, tzinfo=UTC))
    snapshot = _snapshot(registry=newest, registry_ids=frozenset({newest[0].ingest_id}))

    plan = plan_registry(snapshot, **REGISTRY_CONTENT, now=datetime(2026, 12, 5, tzinfo=UTC))

    assert plan.reused
    assert (plan.ingest_id, plan.created_at) == (
        newest[0].ingest_id,
        datetime(2026, 12, 1, tzinfo=UTC),
    )


@pytest.mark.parametrize(
    "change",
    [
        {"labels": labels_table({1: "x", 2: "y"})},
        {"label_mapping": None},
        {"seed": None},
        {"taxonomy": None},
        {"parts": {"s1": "20261101-bbbbbbb"}},
        {"dropped": None},
    ],
    ids=["labels", "label_mapping", "seed", "taxonomy", "parts", "dropped"],
)
def test_a_registry_differing_from_the_newest_in_one_field_is_planned_anew(
    tmp_path: Path, change: dict[str, Any]
):
    newest = _held_registry(tmp_path, datetime(2026, 12, 1, tzinfo=UTC))
    snapshot = _snapshot(registry=newest, registry_ids=frozenset({newest[0].ingest_id}))
    now = datetime(2026, 12, 2, tzinfo=UTC)

    plan = plan_registry(snapshot, **{**REGISTRY_CONTENT, **change}, now=now)

    assert not plan.reused
    assert plan.ingest_id.startswith("20261202-")
    assert plan.created_at == now


def test_a_new_registry_whose_ingest_id_is_taken_is_refused(tmp_path: Path):
    first, _ = _held_registry(tmp_path, datetime(2026, 12, 1, 8, tzinfo=UTC))
    newest = _held_registry(tmp_path, datetime(2026, 12, 1, 9, tzinfo=UTC), dropped=None)
    snapshot = _snapshot(
        registry=newest, registry_ids=frozenset({first.ingest_id, newest[0].ingest_id})
    )

    with pytest.raises(ObjectExists, match=f"_labels/: ingest_id {first.ingest_id} is already"):
        plan_registry(snapshot, **REGISTRY_CONTENT, now=datetime(2026, 12, 1, 10, tzinfo=UTC))


def test_labels_changing_a_column_the_family_may_not_rename_are_refused():
    changed = labels_table().set_column(5, "mapping_source", pa.array(["curated"]))

    with pytest.raises(SchemaValidationError, match=r"\[1\] changed"):
        check_labels(_snapshot(previous=labels_table()), changed)


def _publish(client: FakeS3, root: Path) -> None:
    """Put every file staged under ``root`` into ``client`` at its key."""
    for path in sorted((root / DATASET_BUCKET).rglob("*")):
        if path.is_file():
            key = path.relative_to(root / DATASET_BUCKET).as_posix()
            client.put(DATASET_BUCKET, key, path.read_bytes())


def test_family_snapshot_counts_staged_and_published_ingests_and_keeps_the_newest(
    tmp_path: Path,
):
    stage, published, client = tmp_path / "stage", tmp_path / "published", FakeS3()
    older_part = stage_spec_part(stage, "s1", ["a"], datetime(2026, 12, 1, tzinfo=UTC))
    newer_part = stage_spec_part(published, "s1", ["a", "b"], datetime(2026, 12, 2, tzinfo=UTC))
    older_registry = _held_registry(published, datetime(2026, 12, 1, tzinfo=UTC), dropped=None)
    newer_registry = _held_registry(stage, datetime(2026, 12, 2, tzinfo=UTC))
    _publish(client, published)

    snapshot = family_snapshot(client, stage, tmp_path / "cache", FAMILY)

    assert snapshot.held == {"s1": "s1"}
    assert snapshot.parts["s1"].newest == (
        IngestPart.model_validate_json(
            client.objects[(DATASET_BUCKET, f"pool/{FAMILY}/s1/{newer_part.ingest_id}/ingest.json")]
        ),
        newer_part.sha256,
    )
    assert snapshot.parts["s1"].taken == {older_part.ingest_id, newer_part.ingest_id}
    assert snapshot.registry == newer_registry
    assert snapshot.registry_ids == {older_registry[0].ingest_id, newer_registry[0].ingest_id}
    assert snapshot.previous_labels is not None
    assert snapshot.previous_labels.to_pylist() == labels_table().to_pylist()


def test_family_snapshot_reads_a_published_registrys_labels_through_the_cache_dir(
    tmp_path: Path,
):
    client = FakeS3()
    _held_registry(tmp_path / "published", datetime(2026, 12, 1, tzinfo=UTC))
    _publish(client, tmp_path / "published")
    cache = tmp_path / "cache"

    labels = family_snapshot(client, tmp_path / "stage", cache, FAMILY).previous_labels

    assert labels is not None
    assert labels.to_pylist() == labels_table().to_pylist()
    assert [p.name for p in cache.rglob("labels.parquet")] == ["labels.parquet"]


def _published_part(group: str, ingest: str, created: datetime) -> bytes:
    part = IngestPart(
        schema_version=1,
        family=FAMILY,
        group=group,
        ingest_id=ingest,
        kind="points",
        image_store=STORE,
        source=SOURCE,
        etl=ETL,
        files={"images.parquet": FileEntry(sha256="1" * 64, bytes=1, rows=1)},
        stats=PartStats(n_images=1, n_points=0, image_bytes=1, dropped={}),
        created_at=created,
        content_sha256=ingest.split("-")[1] * 9,
    )
    return dump_manifest(part)


def _published_registry(ingest: str, created: datetime) -> bytes:
    registry = LabelRegistry(
        schema_version=1,
        family=FAMILY,
        ingest_id=ingest,
        files={"labels.parquet": FileEntry(sha256="2" * 64, bytes=1, rows=1)},
        source=SOURCE,
        etl=ETL,
        created_at=created,
        content_sha256=ingest.split("-")[1] * 9,
    )
    return dump_manifest(registry)


def test_latest_ingests_picks_the_newest_created_at_per_group():
    fake = FakeS3()
    # The newer s1 part sorts first by key, so only created_at can pick it.
    objects = {
        "s1/20261201-aaaaaaa": _published_part(
            "s1", "20261201-aaaaaaa", datetime(2026, 12, 1, 12, tzinfo=UTC)
        ),
        "s1/20261201-bbbbbbb": _published_part(
            "s1", "20261201-bbbbbbb", datetime(2026, 12, 1, 8, tzinfo=UTC)
        ),
        "s2/20261101-ccccccc": _published_part(
            "s2", "20261101-ccccccc", datetime(2026, 11, 1, tzinfo=UTC)
        ),
        "_labels/20261202-ddddddd": _published_registry(
            "20261202-ddddddd", datetime(2026, 12, 2, 9, tzinfo=UTC)
        ),
        "_labels/20261202-eeeeeee": _published_registry(
            "20261202-eeeeeee", datetime(2026, 12, 2, 7, tzinfo=UTC)
        ),
    }
    for path, data in objects.items():
        fake.put(DATASET_BUCKET, f"pool/{FAMILY}/{path}/ingest.json", data)
    fake.put(DATASET_BUCKET, f"pool/{FAMILY}/s1/20261201-aaaaaaa/images.parquet", b"t")

    def sha(path: str) -> str:
        return hashlib.sha256(objects[path]).hexdigest()

    assert latest_ingests(fake, DATASET_BUCKET, FAMILY) == [
        IngestRef(group="s1", ingest_id="20261201-aaaaaaa", sha256=sha("s1/20261201-aaaaaaa")),
        IngestRef(group="s2", ingest_id="20261101-ccccccc", sha256=sha("s2/20261101-ccccccc")),
    ]
