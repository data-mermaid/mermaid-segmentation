"""Coralscapes V2's reading of its rows and vocabulary: one group per split, stems as image ids."""

from __future__ import annotations

import json

import pytest

from segdata_etl.datasets.coralscapes_v2 import SOURCE
from segdata_etl.datasets.hf_dense import RowInfo


def test_the_vocabulary_maps_each_string_id_to_its_name() -> None:
    raw = json.dumps({"1": "alpha", "7": "gamma"}).encode()

    assert SOURCE.parse_vocab(raw) == {1: "alpha", 7: "gamma"}


def test_a_row_is_grouped_by_its_split_and_keeps_site_and_split_in_attrs() -> None:
    info = SOURCE.describe({"stem": "a1", "site": "s1"}, "train")

    assert info == RowInfo(
        group="train", stem="a1", source_name="a1", attrs={"site": "s1", "hf_split": "train"}
    )


def test_each_stem_is_its_image_id() -> None:
    infos = [
        SOURCE.describe({"stem": s, "site": "s1"}, g) for s, g in (("a1", "train"), ("b1", "test"))
    ]

    assert SOURCE.assign_ids(infos) == {("train", "a1"): "a1", ("test", "b1"): "b1"}


def test_a_stem_repeated_across_splits_is_refused() -> None:
    infos = [SOURCE.describe({"stem": "a1", "site": "s1"}, g) for g in ("train", "test")]

    with pytest.raises(ValueError, match="a1"):
        SOURCE.assign_ids(infos)
