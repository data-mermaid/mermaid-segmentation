"""Tests for ``segdata_etl.datasets.mermaid``: the annotations read and the label ids."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pytest
from s3_fake import FakeS3

from segdata_etl.datasets import mermaid

BEFORE = datetime(2026, 8, 1, tzinfo=UTC)

RUBBLE = ("aaa", "Rubble", None, None)


def ann(
    image_id: str,
    point_id: str,
    row: int,
    col: int,
    label: tuple[str, str, str | None, str | None] = RUBBLE,
    *,
    updated_on: datetime = BEFORE,
    region: tuple[str, str] = ("r1", "Caribbean"),
) -> dict[str, Any]:
    ba_id, ba_name, gf_id, gf_name = label
    return {
        "id": f"ann-{point_id}",
        "image_id": image_id,
        "point_id": point_id,
        "row": row,
        "col": col,
        "benthic_attribute_id": ba_id,
        "benthic_attribute_name": ba_name,
        "growth_form_id": gf_id,
        "growth_form_name": gf_name,
        "updated_on": updated_on,
        "region_id": region[0],
        "region_name": region[1],
    }


def label_ids_by_pair(
    labels: list[tuple[str, str, str | None, str | None]],
    known: dict[tuple[str, str], int],
) -> dict[tuple[str, str | None], int]:
    rows = [ann("i1", f"p{n}", n, n, label) for n, label in enumerate(labels)]
    labelled, _ = mermaid.with_label_ids(pd.DataFrame(rows), known)
    return {
        (r.benthic_attribute_id, r.growth_form_name): int(r.label_id)
        for r in labelled.itertuples(index=False)
    }


def test_earlier_label_id_gaps_are_kept_and_new_pairs_number_from_the_maximum():
    labels = [(ba, ba, None, None) for ba in ("a", "b", "c", "d")]

    ids = label_ids_by_pair(labels, {("a", ""): 1, ("c", ""): 5})

    assert ids == {("a", None): 1, ("c", None): 5, ("b", None): 6, ("d", None): 7}


def test_annotations_replaced_between_their_head_and_get_raise_annotations_changed(monkeypatch):
    fake = FakeS3()
    fake.put("bucket", "annotations.parquet", b"replaced")
    head = fake.head_object
    # The HEAD reports the ETag of the parquet as it was before the replacement.
    monkeypatch.setattr(fake, "head_object", lambda **kw: {**head(**kw), "ETag": '"before"'})

    with pytest.raises(mermaid.AnnotationsChanged, match="rerun the ingest"):
        mermaid.read_annotations(fake, "s3://bucket/annotations.parquet")
