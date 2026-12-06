"""Tests for the S3 helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import ClientError

from coralnet_scraper import s3_io


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "m"}}, "GetObject")


@pytest.mark.parametrize("code", ["404", "NoSuchKey"])
def test_read_csv_s3_returns_none_when_key_missing(code):
    client = MagicMock()
    client.get_object.side_effect = _client_error(code)
    assert s3_io.read_csv_s3(client, "bkt", "k.csv") is None


@pytest.mark.parametrize("code", ["404", "NoSuchKey", "NotFound"])
def test_object_size_returns_none_for_a_missing_key(code):
    client = MagicMock()
    client.head_object.side_effect = _client_error(code)
    assert s3_io.object_size(client, "bkt", "k.csv") is None


def test_object_size_propagates_other_client_errors():
    client = MagicMock()
    client.head_object.side_effect = _client_error("AccessDenied")
    with pytest.raises(ClientError):
        s3_io.object_size(client, "bkt", "k.csv")


def test_read_csv_s3_propagates_other_client_errors():
    client = MagicMock()
    client.get_object.side_effect = _client_error("AccessDenied")
    with pytest.raises(ClientError):
        s3_io.read_csv_s3(client, "bkt", "k.csv")


@pytest.mark.parametrize("other_key", ["p/s10/_complete.json", "p/s1/_complete.json.bak"])
def test_key_exists_matches_only_the_exact_key(fake_s3, other_key):
    fake_s3.put("b", other_key, b"{}")

    assert s3_io.key_exists(fake_s3, "b", "p/s1/_complete.json") is False


def test_delete_prefix_removes_every_page_of_keys_under_the_prefix_only(fake_s3):
    fake_s3.list_page_size = 2
    inside = [f"p/s1/_partial/page-{n}.csv" for n in range(1, 6)]
    outside = ["p/s1/annotations.csv", "p/s1/_partial", "p/s10/_partial/state.json"]
    for key in inside + outside:
        fake_s3.put("b", key, b"x")

    s3_io.delete_prefix(fake_s3, "b", "p/s1/_partial/")

    assert sorted(k for (_b, k) in fake_s3.objects) == sorted(outside)


def test_delete_keys_batches_at_1000_and_removes_every_key(fake_s3):
    keys = [f"p/s1/images/{n}.jpg" for n in range(2001)]
    for key in keys:
        fake_s3.put("b", key, b"x")
    fake_s3.put("b", "p/s1/keep.csv", b"x")

    s3_io.delete_keys(fake_s3, "b", keys)

    assert fake_s3.delete_objects_calls == [1000, 1000, 1]
    assert list(fake_s3.objects) == [("b", "p/s1/keep.csv")]


def test_delete_keys_raises_naming_the_first_failed_key_and_the_count(fake_s3):
    fake_s3.delete_errors = {"p/b": "AccessDenied", "p/c": "InternalError"}
    for key in ("p/a", "p/b", "p/c"):
        fake_s3.put("b", key, b"x")

    with pytest.raises(RuntimeError, match=r"p/b.*AccessDenied.*2|2.*p/b.*AccessDenied"):
        s3_io.delete_keys(fake_s3, "b", ["p/a", "p/b", "p/c"])


def test_a_chunk_key_round_trips_to_its_page():
    key = s3_io.partial_chunk_key("pfx", 5, 12)
    assert key == "pfx/s5/_partial/page-12.csv"
    assert s3_io.chunk_page(key) == 12


@pytest.mark.parametrize("key", ["pfx/s5/_partial/state.json", "pfx/s5/_partial/page-x.csv"])
def test_chunk_page_is_none_for_a_key_that_is_not_a_chunk(key):
    assert s3_io.chunk_page(key) is None


def test_source_id_of_prefix_reads_a_source_folder():
    assert s3_io.source_id_of_prefix("pfx/s42/") == 42


@pytest.mark.parametrize("folder", ["pfx/_runs/", "pfx/s42x/"])
def test_source_id_of_prefix_is_none_for_any_other_folder(folder):
    assert s3_io.source_id_of_prefix(folder) is None


def test_images_prefix_strips_the_base_prefix_slashes():
    assert s3_io.images_prefix("/pfx/", 5) == "pfx/s5/images/"


def test_run_report_and_source_listing_keys():
    started = datetime(2026, 11, 30, 1, 2, 3, tzinfo=UTC)
    assert s3_io.run_report_key("pfx", started, "ab12cd34") == (
        "pfx/_runs/20261130T010203Z-ab12cd34.json"
    )
    assert s3_io.discovered_source_ids_key("pfx") == "pfx/_meta/discovered_source_ids.json"


def test_pooled_image_ids_reads_one_source_and_drops_suffix_and_extension(fake_s3):
    for key in (
        "images/coralnet/s7/11.jpg",
        "images/coralnet/s7/12~0a1b2c3d.png",
        "images/coralnet/s70/99.jpg",
    ):
        fake_s3.put("mermaid-ic-datasets", key, b"x")
    fake_s3.put("b", "images/coralnet/s7/13.jpg", b"x")

    assert s3_io.pooled_image_ids(fake_s3, 7) == {11, 12}
