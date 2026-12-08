"""``kedro run --pipelines=mermaid_pool_ingest``: its pure nodes and its staged MERMAID part and registry."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets.conftest import crc8, make_repo
from datasets.conftest import jpeg as jpeg_bytes
from datasets.conftest import png as png_bytes
from kedro_run import run_pipeline, unwrapped
from mermaid_fixtures import (
    BRANCHING,
    CUTOFF,
    ENCRUSTING,
    MASSIVE,
    MERMAID_TAXONOMY,
    PARQUET_KEY,
    RUBBLE,
    SRC_BUCKET,
    ann,
    publish_taxonomy,
    seed,
    source_image_gets,
)
from pool.test_seed import publish_pool
from pool.test_stage import REPO as POOL_REPO
from pool.test_stage import SOURCE as POOL_SOURCE
from s3_fake import FakeS3, crc64nvme, quoted_etag
from taxonomy_fixtures import TAXONOMY_VERSION

from segdata_etl.catalog_datasets import PinnedTaxonomy
from segdata_etl.datasets import mermaid
from segdata_etl.datasets.mermaid import AnnotationsFile
from segdata_etl.pipelines.external_pool_ingest.nodes import EmptiedGroups
from segdata_etl.pipelines.mermaid_pool_ingest.nodes import check_inputs
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState, Publishable
from segdata_spec.manifest import Pin
from segdata_spec.pool import IngestPart, LabelRegistry
from segdata_spec.schema import TaxonomyTables
from segdata_spec.stage import stage_part
from segdata_spec.taxonomy import TAXONOMY_NAME

POOL = Path(DATASET_BUCKET) / "pool" / "mermaid"

# An older taxonomy in which growth form g9, ``Branching`` in ``MERMAID_TAXONOMY``, is ``Staghorn``.
OLD_TAXONOMY_VERSION = "20261001-7654321"
OLD_TAXONOMY = TaxonomyTables(
    benthic_attributes=MERMAID_TAXONOMY.benthic_attributes,
    growth_forms=pa.table(
        {"id": ["g2", "g3", "g5", "g9"], "name": ["Encrusting", "Massive", "Massive", "Staghorn"]}
    ),
)
STAGHORN = ("bbb", "Hard coral", "g9", "Staghorn")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    client = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: client)
    return client


@pytest.fixture
def pin(s3: FakeS3, repo: Path) -> tuple[str, str]:
    return TAXONOMY_VERSION, publish_taxonomy(s3, repo.parent, TAXONOMY_VERSION, MERMAID_TAXONOMY)


def _params(stage: Path, pin: tuple[str, str], cutoff: str) -> dict[str, Any]:
    return {
        "stage_dir": str(stage),
        "cache_dir": str(stage.parent / "cache"),
        "taxonomy_version": pin[0],
        "taxonomy_manifest_sha256": pin[1],
        "annotation_date_cutoff": cutoff,
        "workers": 2,
    }


def _ingest(stage: Path, pin: tuple[str, str], *, cutoff: str = CUTOFF) -> None:
    """Run ``mermaid_pool_ingest`` into ``stage``, with the cache next to it."""
    run_pipeline("mermaid_pool_ingest", _params(stage, pin, cutoff))


def _group_dirs(stage: Path, group: str = "mermaid") -> set[Path]:
    root = stage / POOL / group
    return {p for p in root.iterdir() if p.is_dir()} if root.exists() else set()


def _only_part(stage: Path) -> Path:
    (path,) = _group_dirs(stage)
    return path


def _registry_dirs(stage: Path) -> set[Path]:
    return _group_dirs(stage, "_labels")


def _part_json(part: Path) -> IngestPart:
    return IngestPart.model_validate_json((part / "ingest.json").read_bytes())


def _table(directory: Path, name: str) -> list[dict[str, Any]]:
    return pq.read_table(directory / name).to_pylist()


def _copies(part: Path) -> list[dict[str, Any]]:
    lines = (part / "copies.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def _registry_labels(registry: Path) -> dict[int, dict[str, Any]]:
    return {r["label_id"]: r for r in _table(registry, "labels.parquet")}


def _seed_two_images(s3: FakeS3, a: bytes, b: bytes) -> None:
    seed(s3, [ann("a", "p1", 1, 1), ann("b", "p2", 2, 2)], {"a": a, "b": b})


@pytest.mark.parametrize("cutoff", [None, 20260812, "2026-13-01"])
def test_check_inputs_refuses_a_cutoff_that_is_not_an_iso_date_string(cutoff: Any) -> None:
    annotations = AnnotationsFile(
        pd.DataFrame({"updated_on": [pd.Timestamp("2026-08-01", tz="UTC")]}),
        etag="e",
        last_modified="2026-08-02T00:00:00+00:00",
        uri="s3://bucket/annotations.parquet",
    )

    with pytest.raises(ValueError, match="annotation_date_cutoff"):
        check_inputs(cast(Publishable, None), cast(PinnedTaxonomy, None), annotations, cutoff)


def test_end_to_end_stages_a_part_with_images_points_and_copy_plan(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    blobs = {"i1": png_bytes(8, 6), "i2": png_bytes(12, 9), "i3": png_bytes(5, 5)}
    rows = [
        ann("i1", "p1", 10, 20, ENCRUSTING),
        ann("i1", "p2", 30, 40, RUBBLE),
        ann("i2", "p3", 1, 2, RUBBLE, region=("r2", "Pacific")),
        ann("i3", "p4", 7, 8, ENCRUSTING),
    ]
    seed(s3, rows, blobs)
    stage = tmp_path / "stage"

    _ingest(stage, pin)

    part = _only_part(stage)
    images = {r["image_id"]: r for r in _table(part, "images.parquet")}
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

    points = sorted(_table(part, "points.parquet"), key=lambda p: (p["image_id"], p["row"]))
    assert [(p["image_id"], p["row"], p["col"], p["label_id"], p["annotator"]) for p in points] == [
        ("i1", 10, 20, 2, "default"),
        ("i1", 30, 40, 1, "default"),
        ("i2", 1, 2, 1, "default"),
        ("i3", 7, 8, 2, "default"),
    ]

    plan = {c["src_key"]: c for c in _copies(part)}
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
    manifest = _part_json(part)
    assert "copies.jsonl" not in manifest.files
    assert manifest.image_store.model_dump() == {
        "bucket": DATASET_BUCKET,
        "prefix": "images/mermaid/",
        "owner": "segdata",
    }
    assert manifest.source.type == "mermaid-confirmed-annotations"
    assert manifest.source.uri == f"s3://{SRC_BUCKET}/{PARQUET_KEY}"
    assert json.loads(manifest.source.revision)["cutoff"] == CUTOFF
    assert manifest.etl.command == (
        "kedro run --pipelines=mermaid_pool_ingest --params="
        f"annotation_date_cutoff={CUTOFF},stage_dir={stage},"
        f"taxonomy_manifest_sha256={pin[1]},taxonomy_version={pin[0]}"
    )
    assert s3.ops("put") == [] and s3.ops("copy") == []


def test_jpeg_bytes_under_png_key_get_jpg_key_and_jpeg_media_type(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    seed(s3, [ann("j1", "p1", 1, 1)], {"j1": jpeg_bytes(16, 12)})
    stage = tmp_path / "stage"

    _ingest(stage, pin)

    part = _only_part(stage)
    (row,) = _table(part, "images.parquet")
    assert (row["key"], row["media_type"], row["width"], row["height"]) == (
        "j1.jpg",
        "image/jpeg",
        16,
        12,
    )
    (plan,) = _copies(part)
    assert plan["src_key"] == "mermaid/j1.png"
    assert plan["dst_key"] == "images/mermaid/j1.jpg"


def test_multipart_source_etag_records_the_copied_objects_md5_and_keeps_source_fingerprint(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    data = png_bytes(9, 7)
    seed(s3, [ann("m1", "p1", 1, 1)], {"m1": data})
    s3.put(SRC_BUCKET, "mermaid/m1.png", data, etag='"b68d19ab-2"')
    stage = tmp_path / "stage"

    _ingest(stage, pin)

    part = _only_part(stage)
    (row,) = _table(part, "images.parquet")
    assert row["etag"] == hashlib.md5(data).hexdigest()  # noqa: S324
    assert row["crc64nvme"] == crc64nvme(data)
    assert row["size"] == len(data)
    assert row["source_fingerprint"] == "b68d19ab-2"
    assert (row["media_type"], row["width"], row["height"]) == ("image/png", 9, 7)
    (plan,) = _copies(part)
    assert plan["src_etag"] == "b68d19ab-2"
    assert plan["etag"] == row["etag"]
    assert (plan["size"], plan["crc64nvme"]) == (len(data), crc64nvme(data))
    full_reads = [c for c in s3.ops("get") if c[2] == "mermaid/m1.png"]
    assert [c[3].get("IfMatch") for c in full_reads] == ['"b68d19ab-2"']
    assert "Range" not in full_reads[0][3]


def test_source_without_crc64nvme_is_read_in_full_and_checksummed(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    data = png_bytes(6, 4)
    seed(s3, [ann("n1", "p1", 1, 1)], {"n1": data})
    s3.put(SRC_BUCKET, "mermaid/n1.png", data, crc=False)
    stage = tmp_path / "stage"

    _ingest(stage, pin)

    part = _only_part(stage)
    (row,) = _table(part, "images.parquet")
    assert row["crc64nvme"] == crc64nvme(data)
    assert row["etag"] == hashlib.md5(data).hexdigest()  # noqa: S324
    assert row["source_fingerprint"] == row["etag"]
    (plan,) = _copies(part)
    assert plan["crc64nvme"] == crc64nvme(data)


def test_png_404_falls_back_to_the_jpg_key_without_counting_a_deletion(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    seed(s3, [ann("j1", "p1", 1, 1), ann("gone", "p2", 2, 2)], {})
    s3.put(SRC_BUCKET, "mermaid/j1.jpg", jpeg_bytes(10, 8))
    stage = tmp_path / "stage"

    with caplog.at_level("INFO"):
        _ingest(stage, pin)

    part = _only_part(stage)
    (row,) = _table(part, "images.parquet")
    assert row["image_id"] == "j1"
    assert json.loads(row["attrs"])["source_key"] == "mermaid/j1.jpg"
    (plan,) = _copies(part)
    assert plan["src_key"] == "mermaid/j1.jpg"
    assert _part_json(part).stats.dropped["image_deleted_at_source"] == 1
    assert "images found only as .jpg keys: ['j1']" in caplog.text


def test_a_first_ingest_numbers_the_ba_gf_pairs_by_sorted_ids(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    rows = [
        ann("i1", "p1", 1, 1, ENCRUSTING),
        ann("i1", "p2", 2, 2, RUBBLE),
        ann("i1", "p3", 3, 3, BRANCHING),
        ann("i1", "p4", 4, 4, RUBBLE),
    ]
    seed(s3, rows, {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"

    _ingest(stage, pin)

    (registry,) = _registry_dirs(stage)
    assert _registry_labels(registry) == {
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
    points = _table(_only_part(stage), "points.parquet")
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


def test_a_later_ingest_keeps_earlier_label_ids_and_numbers_a_new_pair_after_them(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    first = [
        ann("i1", "p1", 1, 1, RUBBLE),
        ann("i1", "p2", 2, 2, ENCRUSTING),
        ann("i1", "p3", 3, 3, BRANCHING),
    ]
    seed(s3, first, {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"
    _ingest(stage, pin)
    earlier_registries, earlier_parts = _registry_dirs(stage), _group_dirs(stage)
    # MASSIVE sorts between ENCRUSTING and BRANCHING, so fresh numbering would shift BRANCHING.
    seed(s3, [*first, ann("i1", "p4", 4, 4, MASSIVE)], {"i1": png_bytes(4, 4)})

    _ingest(stage, pin)

    (registry,) = _registry_dirs(stage) - earlier_registries
    labels = _registry_labels(registry)
    assert {i: row["name"] for i, row in labels.items()} == {
        1: "Rubble::",
        2: "Hard coral::Encrusting",
        3: "Hard coral::Branching",
        4: "Hard coral::Massive",
    }
    (part,) = _group_dirs(stage) - earlier_parts
    assert sorted((p["row"], p["label_id"]) for p in _table(part, "points.parquet")) == [
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
    ]


def test_a_renamed_benthic_attribute_keeps_its_label_id_and_takes_the_new_name(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    seed(s3, [ann("i1", "p1", 1, 1, RUBBLE)], {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"
    _ingest(stage, pin)
    earlier = _registry_dirs(stage)
    renamed = ("aaa", "Loose rubble", None, None)
    seed(s3, [ann("i1", "p1", 1, 1, renamed)], {"i1": png_bytes(4, 4)})

    _ingest(stage, pin)

    (registry,) = _registry_dirs(stage) - earlier
    assert _registry_labels(registry) == {
        1: {
            "label_id": 1,
            "name": "Loose rubble::",
            "mermaid_benthic_attribute_id": "aaa",
            "mermaid_benthic_attribute": "Loose rubble",
            "mermaid_growth_form": "",
            "mapping_source": "identity",
        }
    }
    assert [p["label_id"] for p in _table(_only_part(stage), "points.parquet")] == [1]


def test_a_renamed_growth_form_keeps_its_label_id_and_takes_the_new_name(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    seed(s3, [ann("i1", "p1", 1, 1, BRANCHING)], {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"
    _ingest(stage, pin)
    earlier = _registry_dirs(stage)
    renamed = ("bbb", "Hard coral", "g9", "Arborescent")
    seed(s3, [ann("i1", "p1", 1, 1, renamed)], {"i1": png_bytes(4, 4)})

    _ingest(stage, pin)

    (registry,) = _registry_dirs(stage) - earlier
    assert {
        i: (r["name"], r["mermaid_growth_form"]) for i, r in _registry_labels(registry).items()
    } == {1: ("Hard coral::Arborescent", "Arborescent")}
    assert [p["label_id"] for p in _table(_only_part(stage), "points.parquet")] == [1]


def test_a_registry_pinning_another_taxonomy_resolves_its_renamed_growth_form(
    s3: FakeS3, pin: tuple[str, str], repo: Path, tmp_path: Path
) -> None:
    old_pin = (
        OLD_TAXONOMY_VERSION,
        publish_taxonomy(s3, repo.parent, OLD_TAXONOMY_VERSION, OLD_TAXONOMY),
    )
    seed(s3, [ann("a", "p1", 1, 1, STAGHORN), ann("a", "p2", 2, 2)], {"a": png_bytes(4, 4)})
    stage = tmp_path / "stage"
    _ingest(stage, old_pin)
    earlier = _registry_dirs(stage)
    rows = [ann("a", "p1", 1, 1, BRANCHING), ann("a", "p2", 2, 2), ann("a", "p3", 3, 3, MASSIVE)]
    seed(s3, rows, {"a": png_bytes(4, 4)})

    _ingest(stage, pin)

    (registry,) = _registry_dirs(stage) - earlier
    names = {i: r["name"] for i, r in _registry_labels(registry).items()}
    assert names == {1: "Rubble::", 2: "Hard coral::Branching", 3: "Hard coral::Massive"}


def test_unchanged_annotations_and_sources_reuse_the_published_part_with_no_read(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    _seed_two_images(s3, png_bytes(4, 4), png_bytes(6, 6))
    _ingest(tmp_path / "stage", pin)
    publish_pool(s3, tmp_path / "stage")
    s3.calls.clear()
    again = tmp_path / "again"

    _ingest(again, pin)

    assert [p for p in again.rglob("*") if p.is_file()] == []
    assert source_image_gets(s3) == []
    assert s3.ops("copy") == []


def test_a_published_part_with_quoted_fingerprints_is_reused_unchanged(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    _seed_two_images(s3, png_bytes(4, 4), png_bytes(6, 6))
    first = tmp_path / "stage"
    _ingest(first, pin)
    publish_pool(s3, first)
    part = _only_part(first)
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
    publish_pool(s3, seeded)
    again = tmp_path / "again"

    _ingest(again, pin)

    assert [p for p in again.rglob("*") if p.is_file()] == []


def test_replaced_source_bytes_get_a_crc_suffixed_key_and_the_only_copy(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    _seed_two_images(s3, png_bytes(4, 4), png_bytes(6, 6))
    stage = tmp_path / "stage"
    _ingest(stage, pin)
    publish_pool(s3, stage)
    earlier = _group_dirs(stage)
    replaced = png_bytes(7, 7)
    s3.put(SRC_BUCKET, "mermaid/b.png", replaced)

    _ingest(stage, pin)

    (part,) = _group_dirs(stage) - earlier
    keys = {r["image_id"]: r["key"] for r in _table(part, "images.parquet")}
    assert keys == {"a": "a.png", "b": f"b~{crc8(replaced)}.png"}
    assert [(c["src_key"], c["dst_key"]) for c in _copies(part)] == [
        ("mermaid/b.png", f"images/mermaid/b~{crc8(replaced)}.png")
    ]


def test_an_unpooled_image_whose_stored_key_holds_its_bytes_keeps_the_key_and_is_not_copied(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    data = png_bytes(4, 4)
    _seed_two_images(s3, data, png_bytes(6, 6))
    s3.put(DATASET_BUCKET, "images/mermaid/a.png", data)
    stage = tmp_path / "stage"

    _ingest(stage, pin)

    part = _only_part(stage)
    keys = {r["image_id"]: r["key"] for r in _table(part, "images.parquet")}
    assert keys == {"a": "a.png", "b": "b.png"}
    assert [c["dst_key"] for c in _copies(part)] == ["images/mermaid/b.png"]


def test_the_registry_records_the_taxonomy_pin_its_labels_are_checked_against(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    seed(s3, [ann("a", "p1", 1, 1, MASSIVE)], {"a": png_bytes(4, 4)})
    stage = tmp_path / "stage"

    _ingest(stage, pin)

    (registry,) = _registry_dirs(stage)
    recorded = LabelRegistry.model_validate_json((registry / "ingest.json").read_bytes())
    assert recorded.taxonomy == Pin(name=TAXONOMY_NAME, version=pin[0], manifest_sha256=pin[1])


@pytest.mark.parametrize(
    ("label", "message"),
    [
        pytest.param(("zzz", "Unknown", None, None), r"benthic attribute ids.*\['zzz'\]", id="ba"),
        pytest.param(("bbb", "Hard coral", "g7", "Tabular"), r"growth form ids.*\['g7'\]", id="gf"),
    ],
)
def test_a_label_id_the_taxonomy_lacks_is_refused_before_staging(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path, label: Any, message: str
) -> None:
    rows = [ann("a", "p1", 1, 1, label), ann("b", "p2", 1, 1)]
    seed(s3, rows, {"a": png_bytes(4, 4), "b": png_bytes(4, 4)})
    stage = tmp_path / "stage"

    with pytest.raises(ValueError, match=message):
        _ingest(stage, pin)

    assert not (stage / POOL).exists()


def test_every_image_dropped_stages_the_registry_and_no_part_and_fails_emptied(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    seed(s3, [ann("gone", "p1", 1, 1)], {})
    stage = tmp_path / "stage"

    with pytest.raises(EmptiedGroups, match="image_deleted_at_source"):
        _ingest(stage, pin)

    assert len(_registry_dirs(stage)) == 1
    assert _group_dirs(stage) == set()


def test_cutoff_keeps_the_named_day_and_drops_the_next_midnight(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    rows = [
        ann("i1", "p1", 1, 1, updated_on=datetime(2026, 11, 20, 23, 59, 59, 999999, tzinfo=UTC)),
        ann("i1", "p2", 2, 2, updated_on=datetime(2026, 11, 21, tzinfo=UTC)),
    ]
    seed(s3, rows, {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"

    _ingest(stage, pin, cutoff="2026-11-20")

    part = _only_part(stage)
    assert [(p["row"], p["col"]) for p in _table(part, "points.parquet")] == [(1, 1)]
    assert _part_json(part).stats.dropped["annotation_after_cutoff"] == 1


def test_zero_byte_source_image_is_dropped_without_a_ranged_get(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    rows = [ann("i1", "p1", 1, 1), ann("empty", "p2", 2, 2)]
    seed(s3, rows, {"i1": png_bytes(4, 4), "empty": b""})
    stage = tmp_path / "stage"

    _ingest(stage, pin)

    part = _only_part(stage)
    assert [r["image_id"] for r in _table(part, "images.parquet")] == ["i1"]
    assert _part_json(part).stats.dropped["image_unreadable_header"] == 1
    assert [c for c in s3.calls if c[0] == "get" and c[2] == "mermaid/empty.png"] == []


def test_dirty_git_refuses_before_reading_the_annotations(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed(s3, [ann("i1", "p1", 1, 1)], {"i1": png_bytes(4, 4)})
    dirty = GitState(sha="abcdef1234567", dirty=True, pushed=True)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _: dirty)

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        _ingest(tmp_path / "stage", pin)

    assert isinstance(unwrapped(caught.value), PublishRefused)
    assert "uncommitted" in str(unwrapped(caught.value))
    assert [c for c in s3.calls if c[0] == "get" and c[2] == PARQUET_KEY] == []


def test_image_deleted_at_source_is_dropped_with_its_points(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    rows = [
        ann("i1", "p1", 1, 1),
        ann("gone", "p2", 2, 2),
        ann("gone", "p3", 3, 3),
    ]
    seed(s3, rows, {"i1": png_bytes(4, 4)})
    stage = tmp_path / "stage"

    _ingest(stage, pin)

    part = _only_part(stage)
    assert [r["image_id"] for r in _table(part, "images.parquet")] == ["i1"]
    assert {p["image_id"] for p in _table(part, "points.parquet")} == {"i1"}
    dropped = _part_json(part).stats.dropped
    assert dropped["image_deleted_at_source"] == 1
    assert dropped["points_of_deleted_images"] == 2


def test_unreadable_header_drops_the_image_and_logs_its_id(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rows = [ann("i1", "p1", 1, 1), ann("bad", "p2", 2, 2)]
    seed(s3, rows, {"i1": png_bytes(4, 4), "bad": b"GIF89a-not-a-supported-format"})
    stage = tmp_path / "stage"

    with caplog.at_level("WARNING"):
        _ingest(stage, pin)

    part = _only_part(stage)
    assert [r["image_id"] for r in _table(part, "images.parquet")] == ["i1"]
    assert _part_json(part).stats.dropped["image_unreadable_header"] == 1
    assert "bad" in caplog.text


def test_large_jpeg_header_extends_the_read(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    base = jpeg_bytes(20, 10)
    # Two COM segments push the SOF past the first 64 KB range.
    com = b"\xff\xfe" + (65_000).to_bytes(2, "big") + b"\x00" * (65_000 - 2)
    data = base[:2] + com + com + base[2:]
    seed(s3, [ann("big", "p1", 1, 1)], {"big": data})
    stage = tmp_path / "stage"

    _ingest(stage, pin)

    (row,) = _table(_only_part(stage), "images.parquet")
    assert (row["width"], row["height"]) == (20, 10)
    assert len(source_image_gets(s3)) == 2  # first range, extended range
