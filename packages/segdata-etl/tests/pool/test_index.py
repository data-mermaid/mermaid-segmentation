"""Tests for ``segdata_etl.pool.index``: the keys new bytes get so a published object is never replaced."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from s3_fake import FakeS3, crc64nvme

from pool.test_seed import publish_pool
from pool.test_stage import FAMILY, _stage_registry_once, labels_table
from segdata_etl.pool.index import assign_pool_keys, previous_labels, stored_matches
from segdata_spec import DATASET_BUCKET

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
