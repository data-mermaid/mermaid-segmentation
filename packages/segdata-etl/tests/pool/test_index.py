"""Tests for ``segdata_etl.pool.index``: the keys new bytes get so a published object is never replaced."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest

from segdata_etl.pool.index import assign_pool_keys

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
