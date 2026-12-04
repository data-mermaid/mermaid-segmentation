"""The committed list of CoralNet sources excluded from the build on purpose."""

from __future__ import annotations

import pyarrow as pa
import pytest

from segdata_etl.datasets.coralnet import raw
from segdata_etl.datasets.coralnet.known_exclusions import (
    PACKAGED_KNOWN_EXCLUSIONS,
    KnownExclusion,
    load_known_exclusions,
    parse_known_exclusions,
    split_exclusions,
)

HEADER = "source_id,kind,reason\n"


def test_rows_parse_keyed_by_source_id() -> None:
    text = HEADER + '3,private,"Permission denied, 2026-12-04"\n17,deleted,HTTP 404\n'

    assert parse_known_exclusions(text) == {
        3: KnownExclusion(3, "private", "Permission denied, 2026-12-04"),
        17: KnownExclusion(17, "deleted", "HTTP 404"),
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("id,kind,reason\n", "header"),
        (HEADER + "x,private,r\n", "bad source_id"),
        (HEADER + "5,private,r\n3,private,r\n", "not above 5"),
        (HEADER + "5,private,r\n5,deleted,r\n", "not above 5"),
        (HEADER + "5,gone,r\n", "kind 'gone'"),
        (HEADER + "5,private, \n", "no reason"),
        (HEADER + "5,private\n", "expected 3 fields"),
    ],
)
def test_a_bad_file_is_refused_naming_the_problem(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_known_exclusions(text)


def test_the_packaged_file_is_valid() -> None:
    known = load_known_exclusions(PACKAGED_KNOWN_EXCLUSIONS)

    assert all(isinstance(sid, int) for sid in known)


def test_split_separates_listed_from_unlisted_exclusions_per_kind() -> None:
    known = {2: KnownExclusion(2, "private", "r")}

    expected, unexpected = split_exclusions(
        {"not_complete": [3, 2], "labelset_missing": [4]}, known
    )

    assert expected == {"not_complete": [2]}
    assert unexpected == {"not_complete": [3], "labelset_missing": [4]}


def _images(*groups: str) -> pa.Table:
    return pa.table({"group": list(groups)})


def test_a_dropped_parent_source_that_is_listed_is_returned() -> None:
    known = {2: KnownExclusion(2, "deleted", "HTTP 404")}

    dropped = raw.check_parent_sources(_images("s1", "s2", "s2"), _images("s1"), known)

    assert dropped == [2]


def test_a_dropped_parent_source_that_is_not_listed_is_refused_with_its_image_count() -> None:
    with pytest.raises(raw.ParentSourceDropped, match=r"s2 \(2 images\)"):
        raw.check_parent_sources(_images("s1", "s2", "s2"), _images("s1"), {})


def test_a_new_source_is_not_a_parent_drop() -> None:
    assert raw.check_parent_sources(_images("s1"), _images("s1", "s9"), {}) == []
