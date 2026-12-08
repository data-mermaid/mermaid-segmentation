"""The key-assignment nodes of the ``catlin_seaview`` pipeline, on in-memory inputs only."""

from __future__ import annotations

import base64
from typing import Any

import pyarrow as pa

from segdata_etl.catalog_datasets import PoolFamilyState
from segdata_etl.datasets.external import IngestedImage, IngestedProbe
from segdata_etl.pipelines.catlin_seaview_pool_ingest.nodes import (
    assign_keys,
    stored_keys_to_check,
)
from segdata_etl.pool.index import pool_index
from segdata_spec.schema import IMAGES_SCHEMA

CRC_SAME = base64.b64encode(bytes.fromhex("0123456789abcdef")).decode()
CRC_NEW = base64.b64encode(bytes.fromhex("fedcba9876543210")).decode()


def _row(image_id: str, group: str, crc: str) -> dict[str, Any]:
    return {
        "image_id": image_id,
        "key": f"{group}/{image_id}.jpg",
        "etag": "e",
        "size": 10,
        "crc64nvme": crc,
        "media_type": "image/jpeg",
        "width": 4,
        "height": 3,
        "group": group,
        "mask_key": None,
        "mask_etag": None,
        "mask_size": None,
        "mask_crc64nvme": None,
        "source_fingerprint": "e",
        "source_name": f"{image_id}.jpg",
        "attrs": None,
    }


def _probe(rows: list[dict[str, Any]]) -> IngestedProbe:
    images = [IngestedImage(r["image_id"], r["group"], f"images/{r['key']}", "e") for r in rows]
    return IngestedProbe(
        images=images, rows={r["image_id"]: r for r in rows}, sniffed={}, unreadable=[]
    )


# Group A has a published part holding a1; group B has no part. The store also holds a2 and b1.
PROBE = _probe(
    [
        _row("b1", "B", CRC_NEW),
        _row("a1", "A", CRC_SAME),
        _row("b2", "B", CRC_NEW),
        _row("a2", "A", CRC_SAME),
    ]
)
STATE = PoolFamilyState(
    stems=frozenset({"A/a1", "A/a2", "B/b1"}),
    indexes={
        "A": pool_index(
            pa.Table.from_pylist([_row("a1", "A", CRC_SAME)], schema=IMAGES_SCHEMA),
            frozenset({"A/a1.jpg"}),
        )
    },
)


def test_only_stored_images_the_group_index_lacks_need_a_head() -> None:
    assert stored_keys_to_check(PROBE, STATE) == ["A/a2.jpg", "B/b1.jpg"]


def test_keys_follow_each_group_index_and_the_heads_in_probe_order() -> None:
    heads = {"A/a2.jpg": (10, CRC_SAME), "B/b1.jpg": (10, CRC_SAME)}

    rows, pooled = assign_keys(PROBE, STATE, heads)

    assert [row["key"] for row in rows] == ["B/b1~fedcba98.jpg", "A/a1.jpg", "B/b2.jpg", "A/a2.jpg"]
    assert pooled == frozenset({"A/a1.jpg", "A/a2.jpg"})
