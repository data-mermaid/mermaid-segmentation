"""UCSD mosaics' reading of its rows and vocabulary: lowercased site groups and the id policy."""

from __future__ import annotations

import json

import pytest

from segdata_etl.datasets.hf_dense import RowInfo
from segdata_etl.datasets.ucsd_mosaics import SOURCE


def _info(site: str, filename: str) -> RowInfo:
    return SOURCE.describe({"filename": filename, "site": site, "original_split": "train"}, "x")


def test_the_vocabulary_maps_each_class_id_to_its_name() -> None:
    raw = json.dumps([{"id": 1, "raw_legend_id": 0, "name": "Acropora (branching)"}]).encode()

    assert SOURCE.parse_vocab(raw) == {1: "Acropora (branching)"}


def test_the_site_becomes_a_lowercase_group_with_its_original_case_in_attrs() -> None:
    info = SOURCE.describe(
        {"filename": "tile_1.jpg", "site": "PALWave13", "original_split": "test"}, "palwave13"
    )

    assert info == RowInfo(
        group="palwave13",
        stem="tile_1",
        source_name="tile_1.jpg",
        attrs={"site": "PALWave13", "original_split": "test"},
    )


def test_unique_stems_are_the_image_ids() -> None:
    ids = SOURCE.assign_ids([_info("FR3", "a.jpg"), _info("FR5", "b.jpg")])

    assert ids == {("fr3", "a"): "a", ("fr5", "b"): "b"}


def test_a_stem_shared_across_sites_makes_every_image_id_group_qualified(
    caplog: pytest.LogCaptureFixture,
) -> None:
    infos = [_info("FR3", "tile_1.jpg"), _info("FR3", "only_fr3.jpg"), _info("FR5", "tile_1.jpg")]

    with caplog.at_level("INFO"):
        ids = SOURCE.assign_ids(infos)

    assert ids == {
        ("fr3", "tile_1"): "fr3/tile_1",
        ("fr3", "only_fr3"): "fr3/only_fr3",
        ("fr5", "tile_1"): "fr5/tile_1",
    }
    assert "group-qualified" in caplog.text


def test_a_stem_repeated_within_one_site_is_refused_naming_the_pair() -> None:
    with pytest.raises(ValueError, match=r"palwave13.*a"):
        SOURCE.assign_ids([_info("PALWave13", "a.jpg"), _info("PALWave13", "sub/a.jpg")])


def test_sites_differing_only_by_case_are_refused_naming_both() -> None:
    with pytest.raises(ValueError, match=r"\['FR5', 'fr5'\]"):
        SOURCE.assign_ids([_info("FR5", "a.jpg"), _info("fr5", "b.jpg")])
