"""What ``_complete.json`` markers record: ``parent`` pins and skipped images."""

from __future__ import annotations

import json

import pytest
from s3_fake import FakeS3

from coralnet_scraper.s3_io import MarkerParent
from segdata_etl.datasets.coralnet.markers import (
    MarkerInfo,
    pinned_of,
    read_markers,
    skipped_of,
)

BUCKET = "src"
PREFIX = "coralnet-public-images"
PIN = {"dataset": "coralnet-raw", "version": "v1", "manifest_sha256": "abc"}


def _marker_key(source_id: int) -> str:
    return f"{PREFIX}/s{source_id}/_complete.json"


def test_only_a_source_whose_marker_has_a_parent_key_is_pinned() -> None:
    s3 = FakeS3()
    s3.put(BUCKET, _marker_key(1), json.dumps({"parent": PIN}).encode())
    s3.put(BUCKET, _marker_key(2), json.dumps({"count": 5}).encode())

    pinned = pinned_of(read_markers(s3, BUCKET, PREFIX, [1, 2, 3], workers=2))

    assert pinned == {1: MarkerParent(**PIN)}


def test_a_malformed_marker_raises_naming_its_source() -> None:
    s3 = FakeS3()
    s3.put(BUCKET, _marker_key(1), json.dumps({"parent": PIN}).encode())
    s3.put(BUCKET, _marker_key(7), b"{not json")

    with pytest.raises(RuntimeError, match="source 7"):
        read_markers(s3, BUCKET, PREFIX, [1, 7], workers=1)


@pytest.mark.parametrize(
    "parent",
    [
        None,
        "v1",
        {},
        False,
        {"dataset": "coralnet-raw", "version": "v1"},
        {"dataset": "coralnet-raw", "version": 1, "manifest_sha256": "abc"},
    ],
)
def test_a_malformed_parent_raises_naming_its_source(parent: object) -> None:
    s3 = FakeS3()
    s3.put(BUCKET, _marker_key(7), json.dumps({"parent": parent}).encode())

    with pytest.raises(RuntimeError, match=r"source 7.*malformed parent"):
        read_markers(s3, BUCKET, PREFIX, [7], workers=1)


def test_read_markers_returns_the_parent_and_skipped_ids_of_each_marked_source() -> None:
    s3 = FakeS3()
    s3.put(
        BUCKET,
        _marker_key(1),
        json.dumps({"parent": PIN, "skipped_image_ids": [5, 3]}).encode(),
    )
    s3.put(BUCKET, _marker_key(2), json.dumps({"count": 5}).encode())

    markers = read_markers(s3, BUCKET, PREFIX, [1, 2, 3], workers=2)

    assert markers == {
        1: MarkerInfo(parent=MarkerParent(**PIN), skipped_image_ids=frozenset({"3", "5"})),
        2: MarkerInfo(parent=None, skipped_image_ids=frozenset()),
    }
    assert skipped_of(markers) == {1: frozenset({"3", "5"})}


@pytest.mark.parametrize("skipped", [None, "5", [5, "6"], [-1], [True], {"5": 1}])
def test_malformed_skipped_image_ids_raise_naming_its_source(skipped: object) -> None:
    s3 = FakeS3()
    s3.put(BUCKET, _marker_key(7), json.dumps({"skipped_image_ids": skipped}).encode())

    with pytest.raises(RuntimeError, match=r"source 7.*malformed skipped_image_ids"):
        read_markers(s3, BUCKET, PREFIX, [7], workers=1)
