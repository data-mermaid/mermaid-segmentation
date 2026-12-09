"""The mask check and the label table the Hugging Face dense builds share."""

from __future__ import annotations

import pyarrow as pa
import pytest

from segdata_etl.datasets import hf_dense

from .hf_helpers import mask_png


def test_label_pixel_counts_refuses_a_mask_holding_an_id_outside_the_vocabulary() -> None:
    mask = mask_png([0, 1, 1, 9], 2, 2)

    assert hf_dense.label_pixel_counts(mask, (2, 2), {1, 9}) == {1: 2, 9: 1}
    with pytest.raises(hf_dense.MaskInvalid, match=r"outside the vocabulary: \[9\]"):
        hf_dense.label_pixel_counts(mask, (2, 2), {1})


def test_labels_table_resolves_vocabulary_names_through_the_curated_map_to_taxonomy_ids() -> None:
    vocab = {1: "alpha", 2: "beta", 3: "gamma"}
    curated = pa.table(
        {
            "label_id": [1, 2, 3],
            "name": ["alpha", "beta", "gamma"],
            "mermaid_benthic_attribute": ["HARD CORAL", None, "unobtainium"],
        }
    )
    attributes = pa.table({"id": ["ba-hc"], "name": ["Hard coral"], "parent_id": [None]})

    labels = hf_dense.labels_table(vocab, curated, attributes)

    assert labels.to_pylist() == [
        {
            "label_id": 1,
            "name": "alpha",
            "mermaid_benthic_attribute_id": "ba-hc",
            "mermaid_benthic_attribute": "Hard coral",
            "mermaid_growth_form": None,
            "mermaid_growth_form_id": None,
            "mapping_source": "curated",
        },
        {
            "label_id": 2,
            "name": "beta",
            "mermaid_benthic_attribute_id": None,
            "mermaid_benthic_attribute": None,
            "mermaid_growth_form": None,
            "mermaid_growth_form_id": None,
            "mapping_source": "curated",
        },
        {
            "label_id": 3,
            "name": "gamma",
            "mermaid_benthic_attribute_id": None,
            "mermaid_benthic_attribute": "unobtainium",
            "mermaid_growth_form": None,
            "mermaid_growth_form_id": None,
            "mapping_source": "curated",
        },
    ]
