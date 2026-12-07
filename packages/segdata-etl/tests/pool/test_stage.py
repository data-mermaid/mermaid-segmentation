"""Tests for ``segdata_etl.pool.stage``: content dedupe of staged parts and the latest ingest per group."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from s3_fake import FakeS3, crc64nvme, md5_hex

from segdata_etl.pool.stage import (
    latest_ingests,
    latest_registry,
    stage_group_part,
    stage_registry,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import ObjectExists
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
    command="segdata pool seed",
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


def staged_ingest(stage: Path, group: str, ingest: str) -> Path:
    return stage / DATASET_BUCKET / "pool" / FAMILY / group / ingest / "ingest.json"


def test_a_part_equal_to_the_latest_published_part_reuses_it_and_writes_nothing(
    tmp_path: Path,
):
    elsewhere = tmp_path / "elsewhere"
    ref = stage_spec_part(elsewhere, "s1", ["a", "b"])
    published = FakeS3()
    published.put(
        DATASET_BUCKET,
        f"pool/{FAMILY}/s1/{ref.ingest_id}/ingest.json",
        staged_ingest(elsewhere, "s1", ref.ingest_id).read_bytes(),
    )
    stage = tmp_path / "stage"
    stage.mkdir()

    found = stage_group_part(
        published,
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        group="s1",
        kind="points",
        part_tables=part_tables("s1", ["a", "b"]),
        image_store=STORE,
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        repo=REPO,
    )

    assert found == (ref, False)
    assert _staged_files(stage) == []


def _at(monkeypatch: pytest.MonkeyPatch, moment: datetime) -> None:
    """Make the ETL stage writers read ``moment`` as now."""

    class _Now(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return moment

    monkeypatch.setattr("segdata_etl.pool.stage.datetime", _Now)


def _stage_group(
    client: FakeS3,
    stage: Path,
    image_ids: list[str],
    image_store: ImageStore = STORE,
    dropped: dict[str, int] | None = None,
) -> tuple[IngestRef, bool]:
    return stage_group_part(
        client,
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        group="s1",
        kind="points",
        part_tables=part_tables("s1", image_ids),
        image_store=image_store,
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        dropped=dropped,
        repo=REPO,
    )


def test_a_part_with_the_newest_parts_tables_and_other_drops_is_staged_anew_the_same_day(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    stage = tmp_path / "stage"
    _at(monkeypatch, datetime(2026, 12, 1, tzinfo=UTC))
    old, _ = _stage_group(FakeS3(), stage, ["a"], dropped={"corrupt": 1})

    ref, created = _stage_group(FakeS3(), stage, ["a"], dropped={"corrupt": 4})

    assert created
    assert ref.ingest_id != old.ingest_id
    part = IngestPart.model_validate_json(staged_ingest(stage, "s1", ref.ingest_id).read_bytes())
    assert part.stats.dropped == {"corrupt": 4}


def test_a_part_equal_to_an_older_staged_part_under_a_newer_published_part_is_staged_anew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    stage, elsewhere, published = tmp_path / "stage", tmp_path / "elsewhere", FakeS3()
    _at(monkeypatch, datetime(2026, 12, 1, tzinfo=UTC))
    old, _ = _stage_group(published, stage, ["a"])
    _at(monkeypatch, datetime(2026, 12, 2, tzinfo=UTC))
    newer = stage_spec_part(elsewhere, "s1", ["a", "b"], datetime(2026, 12, 2, tzinfo=UTC))
    published.put(
        DATASET_BUCKET,
        f"pool/{FAMILY}/s1/{newer.ingest_id}/ingest.json",
        staged_ingest(elsewhere, "s1", newer.ingest_id).read_bytes(),
    )
    _at(monkeypatch, datetime(2026, 12, 3, tzinfo=UTC))

    ref, created = _stage_group(published, stage, ["a"])

    assert created
    assert ref.ingest_id not in (old.ingest_id, newer.ingest_id)


def test_a_part_with_the_newest_parts_tables_on_another_image_store_is_staged_anew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    stage = tmp_path / "stage"
    moved = ImageStore(bucket=DATASET_BUCKET, prefix="images/coralnet-moved/", owner="segdata")
    _at(monkeypatch, datetime(2026, 12, 1, tzinfo=UTC))
    old, _ = _stage_group(FakeS3(), stage, ["a"])
    _at(monkeypatch, datetime(2026, 12, 2, tzinfo=UTC))

    ref, created = _stage_group(FakeS3(), stage, ["a"], moved)

    assert created
    assert ref.ingest_id != old.ingest_id
    assert (
        IngestPart.model_validate_json(
            staged_ingest(stage, "s1", ref.ingest_id).read_bytes()
        ).image_store
        == moved
    )


def test_a_same_day_revert_onto_a_held_ingest_id_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    stage = tmp_path / "stage"
    _at(monkeypatch, datetime(2026, 12, 1, 8, tzinfo=UTC))
    first, _ = _stage_group(FakeS3(), stage, ["a"])
    _at(monkeypatch, datetime(2026, 12, 1, 9, tzinfo=UTC))
    _stage_group(FakeS3(), stage, ["a", "b"])
    _at(monkeypatch, datetime(2026, 12, 1, 10, tzinfo=UTC))

    with pytest.raises(ObjectExists, match=f"s1.*{first.ingest_id}"):
        _stage_group(FakeS3(), stage, ["a"])


def test_a_part_staged_across_midnight_takes_its_id_from_one_clock_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    reads = iter([datetime(2026, 12, 1, 23, 59, 59, tzinfo=UTC), datetime(2026, 12, 2, tzinfo=UTC)])

    class _Ticking(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return next(reads)

    monkeypatch.setattr("segdata_etl.pool.stage.datetime", _Ticking)

    ref, created = _stage_group(FakeS3(), tmp_path / "stage", ["a"])

    assert created
    assert ref.ingest_id.startswith("20261201-")


def _stage_labels(client: FakeS3, stage: Path, names: dict[int, str]) -> tuple[str, str]:
    return stage_registry(
        client,
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        labels=labels_table(names),
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        repo=REPO,
    )


def test_a_registry_reverting_to_an_older_registrys_content_is_staged_as_the_newest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    stage, client = tmp_path / "stage", FakeS3()
    ids = []
    for day, names in ((1, {1: "x"}), (2, {1: "x", 2: "y"}), (3, {1: "x"})):
        _at(monkeypatch, datetime(2026, 12, day, tzinfo=UTC))
        ids.append(_stage_labels(client, stage, names)[0])
    root = stage / DATASET_BUCKET
    for path in root.rglob("ingest.json"):
        client.put(DATASET_BUCKET, path.relative_to(root).as_posix(), path.read_bytes())

    assert len(set(ids)) == 3
    assert ids[2].startswith("20261203-")
    assert latest_registry(client, DATASET_BUCKET, FAMILY)[0] == ids[2]


def test_a_registry_matching_an_older_registry_created_the_same_day_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    stage = tmp_path / "stage"
    for hour, names in ((8, {1: "x"}), (9, {1: "x", 2: "y"})):
        _at(monkeypatch, datetime(2026, 12, 1, hour, tzinfo=UTC))
        _stage_labels(FakeS3(), stage, names)
    _at(monkeypatch, datetime(2026, 12, 1, 10, tzinfo=UTC))

    with pytest.raises(ObjectExists, match="_labels/.*already held"):
        _stage_labels(FakeS3(), stage, {1: "x"})


def test_staging_identical_part_content_twice_returns_the_first_ref_and_writes_nothing(
    tmp_path: Path,
):
    stage = tmp_path / "stage"

    def stage_once() -> tuple[IngestRef, bool]:
        return stage_group_part(
            FakeS3(),
            stage,
            bucket=DATASET_BUCKET,
            family=FAMILY,
            group="s1",
            kind="points",
            part_tables=part_tables("s1", ["a", "b"]),
            image_store=STORE,
            source=SOURCE,
            etl_package="segdata-etl",
            etl_command="test",
            repo=REPO,
        )

    first, created = stage_once()
    files = sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file())
    second, created_again = stage_once()

    assert (created, created_again) == (True, False)
    assert second == first
    assert sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file()) == files
    assert [p.name for p in (stage / DATASET_BUCKET / "pool" / FAMILY / "s1").iterdir()] == [
        first.ingest_id
    ]


def _stage_registry_once(client: FakeS3, stage: Path) -> tuple[str, str]:
    return stage_registry(
        client,
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        labels=labels_table(),
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        repo=REPO,
    )


def _staged_files(stage: Path) -> list[Path]:
    return sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file())


def test_staging_a_registry_with_the_same_mapping_and_seed_again_reuses_it(tmp_path: Path):
    stage = tmp_path / "stage"
    mapping = LabelMapping(source="identity", sha256="9" * 64, n_labels=1, n_mapped=0)
    seed = SeedInfo(
        pin=Pin(name="coralnet-raw", version="20261101-1111111", manifest_sha256="e" * 64),
        dropped={"blank": 2},
    )

    def stage_once() -> tuple[str, str]:
        return stage_registry(
            FakeS3(),
            stage,
            bucket=DATASET_BUCKET,
            family=FAMILY,
            labels=labels_table(),
            source=SOURCE,
            etl_package="segdata-etl",
            etl_command="test",
            label_mapping=mapping,
            seed=seed,
            repo=REPO,
        )

    first = stage_once()
    files = _staged_files(stage)

    assert stage_once() == first
    assert _staged_files(stage) == files


def test_staging_labels_already_published_returns_the_published_registry_and_writes_nothing(
    tmp_path: Path,
):
    elsewhere = tmp_path / "elsewhere"
    registry, sha = spec_stage_registry(
        elsewhere,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        labels=labels_table(),
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        created_at=datetime.now(UTC),
        repo=REPO,
    )
    ingest = (
        elsewhere
        / DATASET_BUCKET
        / "pool"
        / FAMILY
        / "_labels"
        / registry.ingest_id
        / "ingest.json"
    )
    published = FakeS3()
    published.put(
        DATASET_BUCKET,
        f"pool/{FAMILY}/_labels/{registry.ingest_id}/ingest.json",
        ingest.read_bytes(),
    )
    stage = tmp_path / "stage"
    stage.mkdir()

    found = _stage_registry_once(published, stage)

    assert found == (registry.ingest_id, sha)
    assert found[1] == hashlib.sha256(ingest.read_bytes()).hexdigest()
    assert _staged_files(stage) == []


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


def test_latest_ingests_picks_the_newest_created_at_per_group_and_the_newest_registry():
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
    assert latest_registry(fake, DATASET_BUCKET, FAMILY) == (
        "20261202-ddddddd",
        sha("_labels/20261202-ddddddd"),
    )
