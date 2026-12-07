"""Tests for ``segdata pool ingest mermaid``: the staged MERMAID pool part and label registry."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import shlex
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pool.test_seed import publish_pool
from pool.test_stage import REPO as POOL_REPO
from pool.test_stage import SOURCE as POOL_SOURCE
from s3_fake import FakeS3, crc64nvme, quoted_etag
from taxonomy_fixtures import TAXONOMY_VERSION, publish_fixture_taxonomy

from segdata_etl import cli
from segdata_etl.datasets import mermaid
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState
from segdata_spec.layout import MANIFEST_NAME, taxonomy_prefix
from segdata_spec.manifest import Pin, manifest_sha256
from segdata_spec.pool import IngestPart, LabelRegistry
from segdata_spec.schema import LABELS_SCHEMA, TaxonomyTables
from segdata_spec.stage import stage_part
from segdata_spec.taxonomy import TAXONOMY_NAME

from .conftest import jpeg as jpeg_bytes
from .conftest import make_repo
from .conftest import png as png_bytes

SRC_BUCKET = "coral-reef-training"
PARQUET_KEY = "mermaid/mermaid_confirmed_annotations.parquet"
CUTOFF = "2026-08-12"
BEFORE = datetime(2026, 8, 1, tzinfo=UTC)
POOL = Path(DATASET_BUCKET) / "pool" / "mermaid"

_ANNOTATION_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("image_id", pa.string()),
        ("point_id", pa.string()),
        ("row", pa.int64()),
        ("col", pa.int64()),
        ("benthic_attribute_id", pa.string()),
        ("benthic_attribute_name", pa.string()),
        ("growth_form_id", pa.string()),
        ("growth_form_name", pa.string()),
        ("updated_on", pa.timestamp("us", tz="UTC")),
        ("region_id", pa.string()),
        ("region_name", pa.string()),
    ]
)

# Sorted by (ba_id, gf_id or ""): Rubble, Encrusting, Massive, Branching; the name order differs.
RUBBLE = ("aaa", "Rubble", None, None)
ENCRUSTING = ("bbb", "Hard coral", "g2", "Encrusting")
MASSIVE = ("bbb", "Hard coral", "g5", "Massive")
BRANCHING = ("bbb", "Hard coral", "g9", "Branching")


def ann(
    image_id: str,
    point_id: str,
    row: int,
    col: int,
    label: tuple[str, str, str | None, str | None] = RUBBLE,
    *,
    updated_on: datetime = BEFORE,
    region: tuple[str, str] = ("r1", "Caribbean"),
) -> dict[str, Any]:
    ba_id, ba_name, gf_id, gf_name = label
    return {
        "id": f"ann-{point_id}",
        "image_id": image_id,
        "point_id": point_id,
        "row": row,
        "col": col,
        "benthic_attribute_id": ba_id,
        "benthic_attribute_name": ba_name,
        "growth_form_id": gf_id,
        "growth_form_name": gf_name,
        "updated_on": updated_on,
        "region_id": region[0],
        "region_name": region[1],
    }


def parquet_bytes(rows: list[dict[str, Any]]) -> bytes:
    sink = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=_ANNOTATION_SCHEMA), sink)
    return sink.getvalue()


def seed(fake: FakeS3, rows: list[dict[str, Any]], images: dict[str, bytes]) -> None:
    """Seed the annotations and the source images."""
    fake.put(SRC_BUCKET, PARQUET_KEY, parquet_bytes(rows))
    for image_id, data in images.items():
        fake.put(SRC_BUCKET, f"mermaid/{image_id}.png", data)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


MERMAID_TAXONOMY = TaxonomyTables(
    benthic_attributes=pa.table(
        {
            "id": ["aaa", "bbb", "a", "b", "c", "d"],
            "name": ["Rubble", "Hard coral", "A", "B", "C", "D"],
            "parent_id": [None] * 6,
        }
    ),
    growth_forms=pa.table(
        {
            "id": ["g2", "g3", "g5", "g9"],
            "name": ["Encrusting", "Massive", "Massive", "Branching"],
        }
    ),
)


def taxonomy_sha(fake: FakeS3, base: Path) -> str:
    """Publish ``MERMAID_TAXONOMY`` into ``fake`` unless it is there; return its manifest sha256."""
    key = taxonomy_prefix(TAXONOMY_NAME, TAXONOMY_VERSION) + MANIFEST_NAME
    if (DATASET_BUCKET, key) not in fake.objects:
        publish_fixture_taxonomy(fake, base / "repo", MERMAID_TAXONOMY)
    return manifest_sha256(fake.objects[(DATASET_BUCKET, key)])


def ingest(fake: FakeS3, stage: Path, *, cutoff: str = CUTOFF, workers: str = "2") -> int:
    argv = ["pool", "ingest", "mermaid", "--stage-dir", str(stage)]
    argv += ["--cache-dir", str(stage.parent / "cache"), "--annotation-date-cutoff", cutoff]
    argv += ["--taxonomy-version", TAXONOMY_VERSION]
    argv += ["--taxonomy-manifest-sha256", taxonomy_sha(fake, stage.parent)]
    args = cli.build_parser().parse_args([*argv, "--workers", workers])
    return int(args.run(args, fake))


def group_dirs(stage: Path, group: str = "mermaid") -> set[Path]:
    root = stage / POOL / group
    return {p for p in root.iterdir() if p.is_dir()} if root.exists() else set()


def only_part(stage: Path) -> Path:
    (path,) = group_dirs(stage)
    return path


def part_json(part: Path) -> IngestPart:
    return IngestPart.model_validate_json((part / "ingest.json").read_bytes())


def table(directory: Path, name: str) -> list[dict[str, Any]]:
    return pq.read_table(directory / name).to_pylist()


def copies(part: Path) -> list[dict[str, Any]]:
    lines = (part / "copies.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def source_image_gets(fake: FakeS3) -> list[tuple[str, str, str, dict[str, Any]]]:
    return [c for c in fake.ops("get") if c[1] == SRC_BUCKET and c[2] != PARQUET_KEY]


def test_end_to_end_stages_a_part_with_images_points_and_copy_plan(repo, tmp_path):
    fake = FakeS3()
    blobs = {"i1": png_bytes(8, 6), "i2": png_bytes(12, 9), "i3": png_bytes(5, 5)}
    rows = [
        ann("i1", "p1", 10, 20, ENCRUSTING),
        ann("i1", "p2", 30, 40, RUBBLE),
        ann("i2", "p3", 1, 2, RUBBLE, region=("r2", "Pacific")),
        ann("i3", "p4", 7, 8, ENCRUSTING),
    ]
    seed(fake, rows, blobs)
    stage = tmp_path / "stage"

    assert ingest(fake, stage) == 0

    part = only_part(stage)
    images = {r["image_id"]: r for r in table(part, "images.parquet")}
    assert set(images) == {"i1", "i2", "i3"}
    i1 = images["i1"]
    assert i1["key"] == "i1.png"
    assert i1["etag"] == quoted_etag(blobs["i1"]).strip('"')
    assert i1["size"] == len(blobs["i1"])
    assert i1["crc64nvme"] == crc64nvme(blobs["i1"])
    assert i1["source_fingerprint"] == i1["etag"]
    assert (i1["media_type"], i1["width"], i1["height"]) == ("image/png", 8, 6)
    assert i1["group"] == "mermaid"
    assert i1["mask_key"] is None
    assert i1["source_name"] is None
    assert json.loads(i1["attrs"]) == {
        "source_key": "mermaid/i1.png",
        "region_id": "r1",
        "region_name": "Caribbean",
    }
    assert json.loads(images["i2"]["attrs"])["region_name"] == "Pacific"

    points = sorted(table(part, "points.parquet"), key=lambda p: (p["image_id"], p["row"]))
    assert [(p["image_id"], p["row"], p["col"], p["label_id"], p["annotator"]) for p in points] == [
        ("i1", 10, 20, 2, "default"),
        ("i1", 30, 40, 1, "default"),
        ("i2", 1, 2, 1, "default"),
        ("i3", 7, 8, 2, "default"),
    ]

    plan = {c["src_key"]: c for c in copies(part)}
    assert len(plan) == 3
    assert plan["mermaid/i1.png"] == {
        "src_bucket": SRC_BUCKET,
        "src_key": "mermaid/i1.png",
        "src_etag": i1["etag"],
        "etag": i1["etag"],
        "dst_bucket": DATASET_BUCKET,
        "dst_key": "images/mermaid/i1.png",
        "size": len(blobs["i1"]),
        "crc64nvme": crc64nvme(blobs["i1"]),
    }
    manifest = part_json(part)
    assert "copies.jsonl" not in manifest.files
    assert manifest.image_store.model_dump() == {
        "bucket": DATASET_BUCKET,
        "prefix": "images/mermaid/",
        "owner": "segdata",
    }
    assert manifest.source.type == "mermaid-confirmed-annotations"
    assert manifest.source.uri == f"s3://{SRC_BUCKET}/{PARQUET_KEY}"
    assert json.loads(manifest.source.revision)["cutoff"] == CUTOFF
    assert manifest.etl.command.startswith("segdata pool ingest mermaid --stage-dir ")
    assert fake.ops("put") == [] and fake.ops("copy") == []


def test_recorded_command_with_a_spaced_stage_dir_parses_back_to_it(repo, tmp_path):
    fake = FakeS3()
    seed(fake, [ann("a", "p1", 1, 1)], {"a": png_bytes(4, 4)})
    stage = tmp_path / "my stage"
    ingest(fake, stage)

    command = part_json(only_part(stage)).etl.command

    args = cli.build_parser().parse_args(shlex.split(command)[1:])
    assert args.stage_dir == stage


def test_jpeg_bytes_under_png_key_get_jpg_key_and_jpeg_media_type(repo, tmp_path):
    fake = FakeS3()
    seed(fake, [ann("j1", "p1", 1, 1)], {"j1": jpeg_bytes(16, 12)})
    stage = tmp_path / "stage"

    ingest(fake, stage)

    part = only_part(stage)
    (row,) = table(part, "images.parquet")
    assert (row["key"], row["media_type"], row["width"], row["height"]) == (
        "j1.jpg",
        "image/jpeg",
        16,
        12,
    )
    (plan,) = copies(part)
    assert plan["src_key"] == "mermaid/j1.png"
    assert plan["dst_key"] == "images/mermaid/j1.jpg"


def test_multipart_source_etag_records_the_copied_objects_md5_and_keeps_source_fingerprint(
    repo, tmp_path
):
    fake = FakeS3()
    data = png_bytes(9, 7)
    seed(fake, [ann("m1", "p1", 1, 1)], {"m1": data})
    fake.put(SRC_BUCKET, "mermaid/m1.png", data, etag='"b68d19ab-2"')
    stage = tmp_path / "stage"

    ingest(fake, stage)

    part = only_part(stage)
    (row,) = table(part, "images.parquet")
    assert row["etag"] == hashlib.md5(data).hexdigest()  # noqa: S324
    assert row["crc64nvme"] == crc64nvme(data)
    assert row["size"] == len(data)
    assert row["source_fingerprint"] == "b68d19ab-2"
    assert (row["media_type"], row["width"], row["height"]) == ("image/png", 9, 7)
    (plan,) = copies(part)
    assert plan["src_etag"] == "b68d19ab-2"
    assert plan["etag"] == row["etag"]
    assert (plan["size"], plan["crc64nvme"]) == (len(data), crc64nvme(data))
    full_reads = [c for c in fake.ops("get") if c[2] == "mermaid/m1.png"]
    assert [c[3].get("IfMatch") for c in full_reads] == ['"b68d19ab-2"']
    assert "Range" not in full_reads[0][3]


def test_source_without_crc64nvme_is_read_in_full_and_checksummed(repo, tmp_path):
    fake = FakeS3()
    data = png_bytes(6, 4)
    seed(fake, [ann("n1", "p1", 1, 1)], {"n1": data})
    fake.put(SRC_BUCKET, "mermaid/n1.png", data, crc=False)
    stage = tmp_path / "stage"

    ingest(fake, stage)

    part = only_part(stage)
    (row,) = table(part, "images.parquet")
    assert row["crc64nvme"] == crc64nvme(data)
    assert row["etag"] == hashlib.md5(data).hexdigest()  # noqa: S324
    assert row["source_fingerprint"] == row["etag"]
    (plan,) = copies(part)
    assert plan["crc64nvme"] == crc64nvme(data)


def test_png_404_falls_back_to_the_jpg_key_without_counting_a_deletion(repo, tmp_path, caplog):
    fake = FakeS3()
    data = jpeg_bytes(10, 8)
    seed(fake, [ann("j1", "p1", 1, 1), ann("gone", "p2", 2, 2)], {})
    fake.put(SRC_BUCKET, "mermaid/j1.jpg", data)
    stage = tmp_path / "stage"

    with caplog.at_level("INFO"):
        ingest(fake, stage)

    part = only_part(stage)
    (row,) = table(part, "images.parquet")
    assert row["image_id"] == "j1"
    assert json.loads(row["attrs"])["source_key"] == "mermaid/j1.jpg"
    (plan,) = copies(part)
    assert plan["src_key"] == "mermaid/j1.jpg"
    assert part_json(part).stats.dropped["image_deleted_at_source"] == 1
    assert "images found only as .jpg keys: ['j1']" in caplog.text


def registry_dirs(stage: Path) -> set[Path]:
    return group_dirs(stage, "_labels")


def registry_labels(registry: Path) -> dict[int, dict[str, Any]]:
    return {r["label_id"]: r for r in table(registry, "labels.parquet")}


def test_a_first_ingest_numbers_the_ba_gf_pairs_by_sorted_ids(repo, tmp_path):
    fake = FakeS3()
    rows = [
        ann("i1", "p1", 1, 1, ENCRUSTING),
        ann("i1", "p2", 2, 2, RUBBLE),
        ann("i1", "p3", 3, 3, BRANCHING),
        ann("i1", "p4", 4, 4, RUBBLE),
    ]
    seed(fake, rows, {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"

    ingest(fake, stage)

    (registry,) = registry_dirs(stage)
    assert registry_labels(registry) == {
        1: {
            "label_id": 1,
            "name": "Rubble::",
            "mermaid_benthic_attribute_id": "aaa",
            "mermaid_benthic_attribute": "Rubble",
            "mermaid_growth_form": "",
            "mapping_source": "identity",
        },
        2: {
            "label_id": 2,
            "name": "Hard coral::Encrusting",
            "mermaid_benthic_attribute_id": "bbb",
            "mermaid_benthic_attribute": "Hard coral",
            "mermaid_growth_form": "Encrusting",
            "mapping_source": "identity",
        },
        3: {
            "label_id": 3,
            "name": "Hard coral::Branching",
            "mermaid_benthic_attribute_id": "bbb",
            "mermaid_benthic_attribute": "Hard coral",
            "mermaid_growth_form": "Branching",
            "mapping_source": "identity",
        },
    }
    points = table(only_part(stage), "points.parquet")
    assert sorted((p["row"], p["label_id"]) for p in points) == [(1, 2), (2, 1), (3, 3), (4, 1)]
    ingest_json = (registry / "ingest.json").read_bytes()
    mapping = LabelRegistry.model_validate_json(ingest_json).label_mapping
    assert mapping is not None
    entries = [[1, "aaa", ""], [2, "bbb", "Encrusting"], [3, "bbb", "Branching"]]
    digest = hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()
    assert (mapping.source, mapping.sha256, mapping.n_labels, mapping.n_mapped) == (
        "identity",
        digest,
        3,
        3,
    )


def test_a_later_ingest_keeps_earlier_label_ids_and_numbers_a_new_pair_after_them(repo, tmp_path):
    fake = FakeS3()
    first = [
        ann("i1", "p1", 1, 1, RUBBLE),
        ann("i1", "p2", 2, 2, ENCRUSTING),
        ann("i1", "p3", 3, 3, BRANCHING),
    ]
    seed(fake, first, {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"
    ingest(fake, stage)
    earlier_registries, earlier_parts = registry_dirs(stage), group_dirs(stage)
    # MASSIVE sorts between ENCRUSTING and BRANCHING, so fresh numbering would shift BRANCHING.
    seed(fake, [*first, ann("i1", "p4", 4, 4, MASSIVE)], {"i1": png_bytes(4, 4)})

    assert ingest(fake, stage) == 0

    (registry,) = registry_dirs(stage) - earlier_registries
    labels = registry_labels(registry)
    assert {i: row["name"] for i, row in labels.items()} == {
        1: "Rubble::",
        2: "Hard coral::Encrusting",
        3: "Hard coral::Branching",
        4: "Hard coral::Massive",
    }
    (part,) = group_dirs(stage) - earlier_parts
    assert sorted((p["row"], p["label_id"]) for p in table(part, "points.parquet")) == [
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
    ]


def test_a_renamed_benthic_attribute_keeps_its_label_id_and_takes_the_new_name(repo, tmp_path):
    fake = FakeS3()
    seed(fake, [ann("i1", "p1", 1, 1, RUBBLE)], {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"
    ingest(fake, stage)
    earlier = registry_dirs(stage)
    renamed = ("aaa", "Loose rubble", None, None)
    seed(fake, [ann("i1", "p1", 1, 1, renamed)], {"i1": png_bytes(4, 4)})

    assert ingest(fake, stage) == 0

    (registry,) = registry_dirs(stage) - earlier
    assert registry_labels(registry) == {
        1: {
            "label_id": 1,
            "name": "Loose rubble::",
            "mermaid_benthic_attribute_id": "aaa",
            "mermaid_benthic_attribute": "Loose rubble",
            "mermaid_growth_form": "",
            "mapping_source": "identity",
        }
    }
    assert [p["label_id"] for p in table(only_part(stage), "points.parquet")] == [1]


def test_a_renamed_growth_form_keeps_its_label_id_and_takes_the_new_name(repo, tmp_path):
    fake = FakeS3()
    seed(fake, [ann("i1", "p1", 1, 1, BRANCHING)], {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"
    ingest(fake, stage)
    earlier = registry_dirs(stage)
    renamed = ("bbb", "Hard coral", "g9", "Arborescent")
    seed(fake, [ann("i1", "p1", 1, 1, renamed)], {"i1": png_bytes(4, 4)})

    assert ingest(fake, stage) == 0

    (registry,) = registry_dirs(stage) - earlier
    assert {
        i: (r["name"], r["mermaid_growth_form"]) for i, r in registry_labels(registry).items()
    } == {1: ("Hard coral::Arborescent", "Arborescent")}
    assert [p["label_id"] for p in table(only_part(stage), "points.parquet")] == [1]


def seed_two_images(fake: FakeS3, a: bytes, b: bytes) -> None:
    seed(fake, [ann("a", "p1", 1, 1), ann("b", "p2", 2, 2)], {"a": a, "b": b})


def test_unchanged_annotations_and_sources_reuse_the_published_part_with_no_read(repo, tmp_path):
    fake = FakeS3()
    seed_two_images(fake, png_bytes(4, 4), png_bytes(6, 6))
    ingest(fake, tmp_path / "stage")
    publish_pool(fake, tmp_path / "stage")
    fake.calls.clear()
    again = tmp_path / "again"

    assert ingest(fake, again) == 0

    assert [p for p in again.rglob("*") if p.is_file()] == []
    assert source_image_gets(fake) == []
    assert fake.ops("copy") == []


def test_a_published_part_with_quoted_fingerprints_is_reused_unchanged(repo, tmp_path):
    fake = FakeS3()
    seed_two_images(fake, png_bytes(4, 4), png_bytes(6, 6))
    first = tmp_path / "stage"
    ingest(fake, first)
    publish_pool(fake, first)
    part = only_part(first)
    images = pq.read_table(part / "images.parquet")
    quoted = [f'"{fp}"' for fp in images.column("source_fingerprint").to_pylist()]
    seeded = tmp_path / "seeded"
    stage_part(
        seeded,
        bucket=DATASET_BUCKET,
        family="mermaid",
        group="mermaid",
        kind="points",
        part_tables={
            "images.parquet": images.set_column(
                images.schema.get_field_index("source_fingerprint"),
                "source_fingerprint",
                pa.array(quoted),
            ),
            "points.parquet": pq.read_table(part / "points.parquet"),
        },
        image_store=mermaid.IMAGE_STORE,
        source=POOL_SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        created_at=datetime.now(UTC),
        repo=POOL_REPO,
    )
    publish_pool(fake, seeded)
    again = tmp_path / "again"

    assert ingest(fake, again) == 0

    assert [p for p in again.rglob("*") if p.is_file()] == []


def crc8(data: bytes) -> str:
    return base64.b64decode(crc64nvme(data)).hex()[:8]


def test_replaced_source_bytes_get_a_crc_suffixed_key_and_the_only_copy(repo, tmp_path):
    fake = FakeS3()
    seed_two_images(fake, png_bytes(4, 4), png_bytes(6, 6))
    stage = tmp_path / "stage"
    ingest(fake, stage)
    publish_pool(fake, stage)
    earlier = group_dirs(stage)
    replaced = png_bytes(7, 7)
    fake.put(SRC_BUCKET, "mermaid/b.png", replaced)

    assert ingest(fake, stage) == 0

    (part,) = group_dirs(stage) - earlier
    keys = {r["image_id"]: r["key"] for r in table(part, "images.parquet")}
    assert keys == {"a": "a.png", "b": f"b~{crc8(replaced)}.png"}
    assert [(c["src_key"], c["dst_key"]) for c in copies(part)] == [
        ("mermaid/b.png", f"images/mermaid/b~{crc8(replaced)}.png")
    ]


def test_an_unpooled_image_whose_stored_key_holds_its_bytes_keeps_the_key_and_is_not_copied(
    repo, tmp_path
):
    fake = FakeS3()
    data = png_bytes(4, 4)
    seed_two_images(fake, data, png_bytes(6, 6))
    fake.put(DATASET_BUCKET, "images/mermaid/a.png", data)
    stage = tmp_path / "stage"

    ingest(fake, stage)

    part = only_part(stage)
    keys = {r["image_id"]: r["key"] for r in table(part, "images.parquet")}
    assert keys == {"a": "a.png", "b": "b.png"}
    assert [c["dst_key"] for c in copies(part)] == ["images/mermaid/b.png"]


def test_the_registry_records_the_taxonomy_pin_its_labels_are_checked_against(repo, tmp_path):
    fake = FakeS3()
    seed(fake, [ann("a", "p1", 1, 1, MASSIVE)], {"a": png_bytes(4, 4)})
    stage = tmp_path / "stage"

    assert ingest(fake, stage) == 0

    (registry,) = registry_dirs(stage)
    recorded = LabelRegistry.model_validate_json((registry / "ingest.json").read_bytes())
    assert recorded.taxonomy == Pin(
        name="mermaid-benthic",
        version=TAXONOMY_VERSION,
        manifest_sha256=taxonomy_sha(fake, tmp_path),
    )


@pytest.mark.parametrize(
    ("label", "message"),
    [
        pytest.param(("zzz", "Unknown", None, None), r"benthic attribute ids.*\['zzz'\]", id="ba"),
        pytest.param(("bbb", "Hard coral", "g7", "Tabular"), r"growth form ids.*\['g7'\]", id="gf"),
    ],
)
def test_a_label_id_the_taxonomy_lacks_is_refused_before_staging(repo, tmp_path, label, message):
    fake = FakeS3()
    rows = [ann("a", "p1", 1, 1, label), ann("b", "p2", 1, 1)]
    seed(fake, rows, {"a": png_bytes(4, 4), "b": png_bytes(4, 4)})
    stage = tmp_path / "stage"

    with pytest.raises(ValueError, match=message):
        ingest(fake, stage)

    assert not (stage / POOL).exists()


def test_every_image_dropped_stages_the_registry_and_no_part_and_exits_one(repo, tmp_path, caplog):
    fake = FakeS3()
    seed(fake, [ann("gone", "p1", 1, 1)], {})
    stage = tmp_path / "stage"

    with caplog.at_level("ERROR"):
        assert ingest(fake, stage) == 1

    assert len(registry_dirs(stage)) == 1
    assert group_dirs(stage) == set()
    assert "'image_deleted_at_source': 1" in caplog.text


def earlier_labels(entries: list[tuple[int, str, str | None]]) -> pa.Table:
    """An earlier registry's ``labels.parquet`` from ``(label_id, ba_id, growth_form_name)`` entries."""
    return pa.Table.from_pylist(
        [
            {
                "label_id": label_id,
                "name": f"{ba_id}::{gf or ''}",
                "mermaid_benthic_attribute_id": ba_id,
                "mermaid_benthic_attribute": ba_id,
                "mermaid_growth_form": gf,
                "mapping_source": "identity",
            }
            for label_id, ba_id, gf in entries
        ],
        schema=LABELS_SCHEMA,
    )


def label_ids_by_pair(
    labels: list[tuple[str, str, str | None, str | None]],
    earlier: pa.Table,
    form_ids: dict[str, str] | None = None,
) -> dict[tuple[str, str | None], int]:
    rows = [ann("i1", f"p{n}", n, n, label) for n, label in enumerate(labels)]
    known = mermaid.earlier_label_ids(earlier, form_ids or {})
    labelled, _ = mermaid.with_label_ids(pd.DataFrame(rows), known)
    return {
        (r.benthic_attribute_id, r.growth_form_name): int(r.label_id)
        for r in labelled.itertuples(index=False)
    }


def test_earlier_label_id_gaps_are_kept_and_new_pairs_number_from_the_maximum():
    earlier = earlier_labels([(1, "a", None), (5, "c", None)])
    labels = [(ba, ba, None, None) for ba in ("a", "b", "c", "d")]

    ids = label_ids_by_pair(labels, earlier)

    assert ids == {("a", None): 1, ("c", None): 5, ("b", None): 6, ("d", None): 7}


def test_earlier_label_ids_match_on_the_growth_form_id_their_name_resolves_to():
    earlier = earlier_labels([(4, "b", "Branching"), (6, "b", "Massive")])
    form_ids = {"Branching": "g9", "Massive": "g3"}
    labels = [
        ("b", "B", "g9", "Arborescent"),
        ("b", "B", "g3", "Massive"),
        ("b", "B", "g7", "Branching"),
    ]

    ids = label_ids_by_pair(labels, earlier, form_ids)

    assert ids == {("b", "Arborescent"): 4, ("b", "Massive"): 6, ("b", "Branching"): 7}


def test_earlier_label_ids_refuse_a_growth_form_name_the_taxonomy_lacks():
    earlier = earlier_labels([(4, "b", "Branching"), (5, "b", "Tabular")])

    with pytest.raises(ValueError, match=r"\['Tabular'\]"):
        mermaid.earlier_label_ids(earlier, {"Branching": "g9"})


def test_cutoff_keeps_the_named_day_and_drops_the_next_midnight(repo, tmp_path):
    fake = FakeS3()
    rows = [
        ann("i1", "p1", 1, 1, updated_on=datetime(2026, 11, 20, 23, 59, 59, 999999, tzinfo=UTC)),
        ann("i1", "p2", 2, 2, updated_on=datetime(2026, 11, 21, tzinfo=UTC)),
    ]
    seed(fake, rows, {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"

    ingest(fake, stage, cutoff="2026-11-20")

    part = only_part(stage)
    assert [(p["row"], p["col"]) for p in table(part, "points.parquet")] == [(1, 1)]
    assert part_json(part).stats.dropped["annotation_after_cutoff"] == 1


def test_zero_byte_source_image_is_dropped_without_a_ranged_get(repo, tmp_path):
    fake = FakeS3()
    rows = [ann("i1", "p1", 1, 1), ann("empty", "p2", 2, 2)]
    seed(fake, rows, {"i1": png_bytes(4, 4), "empty": b""})
    stage = tmp_path / "stage"

    assert ingest(fake, stage) == 0

    part = only_part(stage)
    assert [r["image_id"] for r in table(part, "images.parquet")] == ["i1"]
    assert part_json(part).stats.dropped["image_unreadable_header"] == 1
    assert [c for c in fake.calls if c[0] == "get" and c[2] == "mermaid/empty.png"] == []


def test_dirty_git_refuses_before_reading_the_annotations(repo, tmp_path, monkeypatch):
    fake = FakeS3()
    seed(fake, [ann("i1", "p1", 1, 1)], {"i1": png_bytes(4, 4)})
    dirty = GitState(sha="abcdef1234567", dirty=True, pushed=True)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _: dirty)

    with pytest.raises(PublishRefused, match="uncommitted"):
        ingest(fake, tmp_path / "stage")

    assert [c for c in fake.calls if c[0] == "get" and c[2] == PARQUET_KEY] == []


def test_image_deleted_at_source_is_dropped_with_its_points(repo, tmp_path):
    fake = FakeS3()
    rows = [
        ann("i1", "p1", 1, 1),
        ann("gone", "p2", 2, 2),
        ann("gone", "p3", 3, 3),
    ]
    seed(fake, rows, {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"

    ingest(fake, stage)

    part = only_part(stage)
    assert [r["image_id"] for r in table(part, "images.parquet")] == ["i1"]
    assert {p["image_id"] for p in table(part, "points.parquet")} == {"i1"}
    dropped = part_json(part).stats.dropped
    assert dropped["image_deleted_at_source"] == 1
    assert dropped["points_of_deleted_images"] == 2


def test_unreadable_header_drops_the_image_and_logs_its_id(repo, tmp_path, caplog):
    fake = FakeS3()
    rows = [ann("i1", "p1", 1, 1), ann("bad", "p2", 2, 2)]
    seed(fake, rows, {"i1": png_bytes(4, 4), "bad": b"GIF89a-not-a-supported-format"})
    stage = tmp_path / "stage"

    with caplog.at_level("WARNING"):
        ingest(fake, stage)

    part = only_part(stage)
    assert [r["image_id"] for r in table(part, "images.parquet")] == ["i1"]
    assert part_json(part).stats.dropped["image_unreadable_header"] == 1
    assert "bad" in caplog.text


def test_large_jpeg_header_extends_the_read(repo, tmp_path):
    fake = FakeS3()
    base = jpeg_bytes(20, 10)
    # Two COM segments push the SOF past the first 64 KB range.
    com = b"\xff\xfe" + (65_000).to_bytes(2, "big") + b"\x00" * (65_000 - 2)
    data = base[:2] + com + com + base[2:]
    seed(fake, [ann("big", "p1", 1, 1)], {"big": data})
    stage = tmp_path / "stage"

    ingest(fake, stage)

    (row,) = table(only_part(stage), "images.parquet")
    assert (row["width"], row["height"]) == (20, 10)
    assert len(source_image_gets(fake)) == 2  # first range, extended range


def test_annotations_replaced_between_their_head_and_get_raise_annotations_changed(monkeypatch):
    fake = FakeS3()
    fake.put("bucket", "annotations.parquet", b"replaced")
    head = fake.head_object
    # The HEAD reports the ETag of the parquet as it was before the replacement.
    monkeypatch.setattr(fake, "head_object", lambda **kw: {**head(**kw), "ETag": '"before"'})

    with pytest.raises(mermaid.AnnotationsChanged, match="rerun the ingest"):
        mermaid.read_annotations(fake, "s3://bucket/annotations.parquet")
