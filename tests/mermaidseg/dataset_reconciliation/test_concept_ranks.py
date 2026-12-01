"""The concept channel layout and the parser of ``rank__value`` channel names."""

from __future__ import annotations

import pandas as pd
import pytest

from mermaidseg.dataset_reconciliation.concept_ranks import (
    TAXONOMIC_CONCEPTS,
    ConceptLayout,
    RankSlice,
    split_channel,
)
from mermaidseg.io import REPO_ROOT
from tests.conftest import CBM_CONCEPT_VALUE2ID

CBM_FINAL_CONCEPTS = REPO_ROOT / "configs" / "label_spaces" / "cbm_final" / "concepts.csv"


def test_a_layout_from_names_holds_each_rank_slice_and_the_binary_tail():
    names = [
        "kingdom__animalia",
        "kingdom__none",
        "class__a",
        "class__b",
        "class__c",
        "live",
        "sand",
    ]

    layout = ConceptLayout.from_channel_names(names)

    assert layout.ranks == (
        RankSlice(rank="kingdom", start=0, stop=2, values=("animalia", "none"), none_index=1),
        RankSlice(rank="class", start=2, stop=5, values=("a", "b", "c"), none_index=None),
    )
    assert layout.binary_names == ("live", "sand")
    assert layout.binary_offset == 5


def test_a_rank_whose_channels_are_not_contiguous_raises():
    with pytest.raises(ValueError, match="kingdom concept channels are not contiguous"):
        ConceptLayout.from_channel_names(["kingdom__a", "class__a", "kingdom__b"])


@pytest.mark.parametrize(
    ("names", "match"),
    [
        (["class__a", "kingdom__a"], "TAXONOMIC_CONCEPTS order"),
        (["kingdom__a", "live", "class__a"], "follow the binary channel 'live'"),
    ],
)
def test_ranks_out_of_order_or_after_a_binary_channel_raise(names, match):
    with pytest.raises(ValueError, match=match):
        ConceptLayout.from_channel_names(names)


def test_a_channel_with_an_unknown_rank_prefix_raises():
    with pytest.raises(ValueError, match="unknown rank prefix 'coral'"):
        split_channel("coral__alive")


def test_the_layout_from_concept_value2id_matches_the_layout_from_its_channel_names():
    names = [f"{rank}__{value}" for rank in TAXONOMIC_CONCEPTS for value in ("a", "b")]

    layout = ConceptLayout.from_concept_value2id(CBM_CONCEPT_VALUE2ID)

    assert layout == ConceptLayout.from_channel_names([*names, "bleached"])


def test_the_committed_cbm_final_layout_matches_the_rank_column_of_its_concepts_table():
    rows = pd.read_csv(CBM_FINAL_CONCEPTS, keep_default_na=False)
    expected = [
        (rank, int(group.index.min()), int(group.index.max()) + 1)
        for rank, group in rows[rows["rank"] != ""].groupby("rank", sort=False)
    ]

    layout = ConceptLayout.from_channel_names(rows["name"].tolist())

    assert [(rank.rank, rank.start, rank.stop) for rank in layout.ranks] == expected
    assert layout.binary_offset == int((rows["rank"] != "").sum())
