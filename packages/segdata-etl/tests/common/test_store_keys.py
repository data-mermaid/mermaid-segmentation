"""Tests for ``segdata_etl.common.store_keys``: the keys new bytes get so a published object is never replaced."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from s3_fake import FakeS3, crc64nvme

from segdata_etl.common.store_keys import (
    MASK_COLUMNS,
    assign_store_keys,
    stored_ids,
    stored_matches,
)
from segdata_spec import DATASET_BUCKET

# CRC64NVME whose bytes are 0a1b2c3d4e5f6071.
NEW_CRC = "ChssPU5fYHE="
OTHER_CRC = "AAAAAAAAAAA="


def _suffixed(row: Mapping[str, Any], suffix: str) -> str:
    return f"s1/{row['image_id']}~{suffix}.jpg"


@pytest.mark.parametrize(
    ("stored", "matches", "expected"),
    [
        pytest.param(set(), set(), "s1/n.jpg", id="new-id-not-stored"),
        pytest.param({"s1/n"}, {"n"}, "s1/n.jpg", id="stored-with-same-bytes"),
        pytest.param({"s1/n"}, set(), "s1/n~0a1b2c3d.jpg", id="stored-other-bytes"),
    ],
)
def test_assign_store_keys_never_points_a_new_byte_string_at_a_published_key(
    stored, matches, expected
):
    row = {
        "image_id": "n",
        "key": "s1/n.jpg",
        "size": 10,
        "crc64nvme": NEW_CRC,
        "media_type": "image/jpeg",
    }

    keys = assign_store_keys([row], frozenset(stored), frozenset(matches), _suffixed)

    assert keys == [expected]


def test_assign_store_keys_keys_masks_by_the_mask_columns():
    row = {
        "image_id": "a",
        "key": "s1/a.jpg",
        "size": 10,
        "crc64nvme": OTHER_CRC,
        "mask_key": "s1/a_mask.png",
        "mask_size": 5,
        "mask_crc64nvme": NEW_CRC,
    }

    keys = assign_store_keys(
        [row],
        frozenset({"s1/a_mask"}),
        frozenset(),
        lambda r, suffix: f"s1/{r['image_id']}~{suffix}_mask.png",
        columns=MASK_COLUMNS,
    )

    assert keys == ["s1/a~0a1b2c3d_mask.png"]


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

    matches = stored_matches(
        client, [row], frozenset({"g/n_mask"}), "images/d/", columns=MASK_COLUMNS
    )

    assert matches == {"n"}


@pytest.mark.parametrize(
    ("stored_bytes", "expected"),
    [
        pytest.param(b"same", frozenset({"n"}), id="unsuffixed-object-holds-the-bytes"),
        pytest.param(b"other", frozenset(), id="unsuffixed-object-holds-other-bytes"),
        pytest.param(None, frozenset(), id="unsuffixed-object-gone-by-its-head"),
    ],
)
def test_stored_matches_heads_the_unsuffixed_key_of_a_listed_id(stored_bytes, expected):
    client = FakeS3()
    if stored_bytes is not None:
        client.put(DATASET_BUCKET, "images/mermaid/n.jpg", stored_bytes)
    row = {"image_id": "n", "key": "n.jpg", "size": 4, "crc64nvme": crc64nvme(b"same")}

    matches = stored_matches(client, [row], frozenset({"n"}), "images/mermaid/")

    assert matches == expected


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


def _hf_row(key: str, image_id: str = "x") -> dict[str, Any]:
    return {"image_id": image_id, "key": key, "size": 4, "crc64nvme": NEW_CRC}


def test_assign_store_keys_matches_an_hf_row_by_its_key_stem_not_its_image_id():
    row = _hf_row("g/a.png")
    make = lambda r, suffix: f"g/a~{suffix}.png"  # noqa: E731

    other = assign_store_keys([row], frozenset({"g/a"}), frozenset(), make)
    same = assign_store_keys([row], frozenset({"g/a"}), frozenset({"x"}), make)

    assert (other, same) == (["g/a~0a1b2c3d.png"], ["g/a.png"])


def test_assign_store_keys_keeps_the_key_of_a_row_whose_stem_is_not_stored():
    row = _hf_row("g/a.png")

    keys = assign_store_keys([row], frozenset({"x"}), frozenset(), _suffixed)

    assert keys == ["g/a.png"]


def test_stored_matches_matches_a_mask_row_on_its_label_stem():
    client = FakeS3()
    client.put(DATASET_BUCKET, "images/d/g/a_label.png", b"mask")
    row = {
        **_hf_row("g/a.png"),
        "mask_key": "g/a_label.png",
        "mask_size": 4,
        "mask_crc64nvme": crc64nvme(b"mask"),
    }

    matches = stored_matches(
        client, [row], frozenset({"g/a_label"}), "images/d/", columns=MASK_COLUMNS
    )

    assert matches == {"x"}


def test_stored_matches_makes_no_head_for_a_row_whose_stem_is_not_stored():
    client = FakeS3()
    client.calls.clear()

    matches = stored_matches(client, [_hf_row("g/a.png")], frozenset({"x"}), "images/d/")

    assert matches == frozenset()
    assert client.calls == []
