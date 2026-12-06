"""Tests for the helpers shared by the versioned-dataset builders."""

from __future__ import annotations

import pyarrow as pa

from segdata_etl.common import versions


def test_bare_fingerprints_strips_quotes_and_keeps_bare_values_and_other_columns():
    images = pa.table({"image_id": ["a", "b"], "source_fingerprint": ['"e1"', "e2"]})

    bare = versions.bare_fingerprints(images)

    assert bare.column("source_fingerprint").to_pylist() == ["e1", "e2"]
    assert bare.column("image_id").to_pylist() == ["a", "b"]
    assert bare.schema == images.schema
