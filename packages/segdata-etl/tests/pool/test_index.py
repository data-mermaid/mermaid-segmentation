"""Tests for ``segdata_etl.pool.index``: the keys new bytes get so a published object is never replaced."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from s3_fake import FakeS3, crc64nvme

from pool.test_seed import publish_pool
from pool.test_stage import (
    FAMILY,
    REPO,
    SOURCE,
    STORE,
    _stage_registry_once,
    labels_table,
    part_tables,
)
from segdata_etl.pool.index import (
    MASK_COLUMNS,
    assign_pool_keys,
    group_index,
    pool_keys,
    previous_labels,
    stored_ids,
    stored_matches,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.stage import stage_part

# CRC64NVME whose bytes are 0a1b2c3d4e5f6071.
NEW_CRC = "ChssPU5fYHE="
POOLED_CRC = "AAAAAAAAAAA="
POOLED = {"a": ("s1/pooled-a.jpg", 10, POOLED_CRC)}


def _suffixed(row: Mapping[str, Any], suffix: str) -> str:
    return f"s1/{row['image_id']}~{suffix}.jpg"


@pytest.mark.parametrize(
    ("image_id", "size", "crc", "stored", "matches", "expected"),
    [
        pytest.param("a", 10, POOLED_CRC, {"a"}, set(), "s1/pooled-a.jpg", id="pooled-bytes"),
        pytest.param("n", 10, NEW_CRC, set(), set(), "s1/n.jpg", id="new-id-not-stored"),
        pytest.param("n", 10, NEW_CRC, {"n"}, {"n"}, "s1/n.jpg", id="stored-with-same-bytes"),
        pytest.param("n", 10, NEW_CRC, {"n"}, set(), "s1/n~0a1b2c3d.jpg", id="stored-other-bytes"),
        pytest.param("a", 10, NEW_CRC, {"a"}, set(), "s1/a~0a1b2c3d.jpg", id="pooled-other-crc"),
        pytest.param(
            "a", 11, POOLED_CRC, {"a"}, set(), "s1/a~00000000.jpg", id="pooled-other-size"
        ),
    ],
)
def test_assign_pool_keys_never_points_a_new_byte_string_at_a_published_key(
    image_id, size, crc, stored, matches, expected
):
    row = {
        "image_id": image_id,
        "key": f"s1/{image_id}.jpg",
        "size": size,
        "crc64nvme": crc,
        "media_type": "image/jpeg",
    }

    keys = assign_pool_keys([row], POOLED, frozenset(stored), frozenset(matches), _suffixed)

    assert keys == [expected]


@pytest.mark.parametrize(
    ("mask_size", "mask_crc", "expected"),
    [
        pytest.param(5, POOLED_CRC, "s1/a_mask.png", id="pooled-mask-bytes-other-image-bytes"),
        pytest.param(5, NEW_CRC, "s1/a~0a1b2c3d_mask.png", id="other-mask-bytes-pooled-image"),
    ],
)
def test_assign_pool_keys_keys_masks_by_the_mask_columns(mask_size, mask_crc, expected):
    row = {
        "image_id": "a",
        "key": "s1/a.jpg",
        "size": 10,
        "crc64nvme": NEW_CRC if mask_crc == POOLED_CRC else POOLED_CRC,
        "mask_key": "s1/a_mask.png",
        "mask_size": mask_size,
        "mask_crc64nvme": mask_crc,
    }
    masks = {"a": ("s1/a_mask.png", 5, POOLED_CRC)}

    keys = assign_pool_keys(
        [row],
        masks,
        frozenset({"a"}),
        frozenset(),
        lambda r, suffix: f"s1/{r['image_id']}~{suffix}_mask.png",
        columns=MASK_COLUMNS,
    )

    assert keys == [expected]


def test_stored_matches_compares_the_mask_columns_at_the_mask_key():
    client = FakeS3()
    client.put(DATASET_BUCKET, "images/d/g/n_mask.png", b"mask")
    row = {
        "image_id": "n",
        "key": "g/n.jpg",
        "size": 99,
        "crc64nvme": crc64nvme(b"image"),
        "mask_key": "g/n_mask.png",
        "mask_size": 4,
        "mask_crc64nvme": crc64nvme(b"mask"),
    }

    matches = stored_matches(client, [row], {}, frozenset({"n"}), "images/d/", columns=MASK_COLUMNS)

    assert matches == {"n"}


def test_pool_keys_pools_a_published_key_and_stored_bytes_but_not_a_suffixed_key():
    client = FakeS3()
    client.put(DATASET_BUCKET, "images/d/s1/m.jpg", b"same")
    client.put(DATASET_BUCKET, "images/d/s1/x.jpg", b"stored")
    rows = [
        {"image_id": "a", "key": "s1/a.jpg", "size": 10, "crc64nvme": POOLED_CRC},
        {"image_id": "m", "key": "s1/m.jpg", "size": 4, "crc64nvme": crc64nvme(b"same")},
        {"image_id": "x", "key": "s1/x.jpg", "size": 5, "crc64nvme": NEW_CRC},
    ]

    keys, pooled = pool_keys(
        client,
        rows,
        POOLED,
        frozenset({"s1/pooled-a.jpg"}),
        frozenset({"s1/m", "s1/x"}),
        "images/d/",
        _suffixed,
    )

    assert keys == ["s1/pooled-a.jpg", "s1/m.jpg", "s1/x~0a1b2c3d.jpg"]
    assert pooled == {"s1/pooled-a.jpg", "s1/m.jpg"}


@pytest.mark.parametrize(
    ("stored_bytes", "expected"),
    [
        pytest.param(b"same", frozenset({"n"}), id="unsuffixed-object-holds-the-bytes"),
        pytest.param(None, frozenset(), id="unsuffixed-object-gone-by-its-head"),
    ],
)
def test_stored_matches_heads_the_unsuffixed_key_of_a_listed_id(stored_bytes, expected):
    client = FakeS3()
    if stored_bytes is not None:
        client.put(DATASET_BUCKET, "images/mermaid/n.jpg", stored_bytes)
    row = {"image_id": "n", "key": "n.jpg", "size": 4, "crc64nvme": crc64nvme(b"same")}

    matches = stored_matches(client, [row], {}, frozenset({"n"}), "images/mermaid/")

    assert matches == expected


def test_previous_labels_reads_a_published_registry_through_the_cache_dir(tmp_path):
    client = FakeS3()
    _stage_registry_once(client, tmp_path / "published")
    publish_pool(client, tmp_path / "published")
    cache = tmp_path / "cache"

    labels = previous_labels(client, tmp_path / "stage", cache, FAMILY)

    assert labels is not None
    assert labels.to_pylist() == labels_table().to_pylist()
    assert [p.name for p in cache.rglob("labels.parquet")] == ["labels.parquet"]


def _stage_at(stage: Path, tables: dict[str, pa.Table], day: int) -> None:
    stage_part(
        stage,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        group="s1",
        kind="points",
        part_tables=tables,
        image_store=STORE,
        source=SOURCE,
        etl_package="segdata-etl",
        etl_command="test",
        created_at=datetime(2026, 12, day, tzinfo=UTC),
        repo=REPO,
    )


def test_group_index_keeps_each_images_row_from_the_newest_part_that_holds_it(tmp_path):
    client = FakeS3()
    _stage_at(tmp_path / "published", part_tables("s1", ["1", "2"]), 1)
    publish_pool(client, tmp_path / "published")
    newer = part_tables("s1", ["2", "3"])
    images = newer["images.parquet"]
    keys = images.set_column(
        images.schema.get_field_index("key"), "key", [["2~0a1b2c3d.jpg", "3.jpg"]]
    )
    _stage_at(tmp_path / "stage", {**newer, "images.parquet": keys}, 2)

    index = group_index(client, tmp_path / "stage", tmp_path / "cache", FAMILY, "s1")

    assert index.images.column("image_id").to_pylist() == ["1", "2", "3"]
    assert {i: key for i, (key, _, _) in index.objects.items()} == {
        "1": "1.jpg",
        "2": "2~0a1b2c3d.jpg",
        "3": "3.jpg",
    }
    assert index.published_keys == {"1.jpg", "2.jpg"}


def test_group_index_of_a_group_with_no_part_is_empty(tmp_path):
    index = group_index(FakeS3(), tmp_path / "stage", tmp_path / "cache", FAMILY, "s1")

    assert (index.images.num_rows, index.objects) == (0, {})


def test_stored_ids_strip_only_a_crc_suffix_and_the_extension():
    fake = FakeS3()
    names = (
        "c~0a1b2c3d.jpg",
        "x~y.png",
        "a.b.png",
        "g/d_mask.png",
        "g/e~0a1b2c3d_mask.png",
        "g/f~0a1b2c3d_label.png",
    )
    for name in names:
        fake.put(DATASET_BUCKET, f"images/mermaid/{name}", b"x")

    assert stored_ids(fake, "images/mermaid/") == {
        "c",
        "x~y",
        "a.b",
        "g/d_mask",
        "g/e_mask",
        "g/f_label",
    }
