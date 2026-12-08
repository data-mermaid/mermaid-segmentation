"""Tests for the pure MERMAID ingest helpers: label numbering and the annotations read."""

from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pytest
from mermaid_fixtures import ann
from s3_fake import FakeS3

from segdata_etl.datasets import mermaid
from segdata_spec.schema import LABELS_SCHEMA


def earlier_labels(entries: list[tuple[int, str, str | None]]) -> pa.Table:
    """An earlier registry's ``labels.parquet`` from ``(label_id, ba_id, growth_form_name)`` entries."""
    return pa.Table.from_pylist(
        [
            {
                "label_id": label_id,
                "name": f"{ba_id}::{gf or ''}",
                "mermaid_benthic_attribute_id": ba_id,
                "mermaid_benthic_attribute": ba_id,
                "mermaid_growth_form": gf,
                "mapping_source": "identity",
            }
            for label_id, ba_id, gf in entries
        ],
        schema=LABELS_SCHEMA,
    )


def label_ids_by_pair(
    labels: list[tuple[str, str, str | None, str | None]],
    earlier: pa.Table,
    form_ids: dict[str, str] | None = None,
) -> dict[tuple[str, str | None], int]:
    rows = [ann("i1", f"p{n}", n, n, label) for n, label in enumerate(labels)]
    known = mermaid.earlier_label_ids(earlier, form_ids or {})
    labelled, _ = mermaid.with_label_ids(pd.DataFrame(rows), known)
    return {
        (r.benthic_attribute_id, r.growth_form_name): int(r.label_id)
        for r in labelled.itertuples(index=False)
    }


def test_earlier_label_id_gaps_are_kept_and_new_pairs_number_from_the_maximum():
    earlier = earlier_labels([(1, "a", None), (5, "c", None)])
    labels = [(ba, ba, None, None) for ba in ("a", "b", "c", "d")]

    ids = label_ids_by_pair(labels, earlier)

    assert ids == {("a", None): 1, ("c", None): 5, ("b", None): 6, ("d", None): 7}


def test_earlier_label_ids_match_on_the_growth_form_id_their_name_resolves_to():
    earlier = earlier_labels([(4, "b", "Branching"), (6, "b", "Massive")])
    form_ids = {"Branching": "g9", "Massive": "g3"}
    labels = [
        ("b", "B", "g9", "Arborescent"),
        ("b", "B", "g3", "Massive"),
        ("b", "B", "g7", "Branching"),
    ]

    ids = label_ids_by_pair(labels, earlier, form_ids)

    assert ids == {("b", "Arborescent"): 4, ("b", "Massive"): 6, ("b", "Branching"): 7}


def test_earlier_label_ids_refuse_a_growth_form_name_the_taxonomy_lacks():
    earlier = earlier_labels([(4, "b", "Branching"), (5, "b", "Tabular")])

    with pytest.raises(ValueError, match=r"\['Tabular'\]"):
        mermaid.earlier_label_ids(earlier, {"Branching": "g9"})


def test_annotations_replaced_between_their_head_and_get_raise_annotations_changed(monkeypatch):
    fake = FakeS3()
    fake.put("bucket", "annotations.parquet", b"replaced")
    head = fake.head_object
    # The HEAD reports the ETag of the parquet as it was before the replacement.
    monkeypatch.setattr(fake, "head_object", lambda **kw: {**head(**kw), "ETag": '"before"'})

    with pytest.raises(mermaid.AnnotationsChanged, match="rerun the ingest"):
        mermaid.read_annotations(fake, "s3://bucket/annotations.parquet")
