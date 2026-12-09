"""PyArrow schema and primary key of the CoralNet annotations frame."""

from __future__ import annotations

import pyarrow as pa

ANNOTATIONS_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("source_id", pa.int32(), nullable=False),
        pa.field("image_id", pa.string(), nullable=False),
        pa.field("row", pa.int32(), nullable=False),
        pa.field("col", pa.int32(), nullable=False),
        pa.field("coralnet_id", pa.int32(), nullable=False),
        pa.field("status", pa.dictionary(pa.int32(), pa.string()), nullable=True),
    ]
)

ANNOTATIONS_PRIMARY_KEY: tuple[str, ...] = ("source_id", "image_id", "row", "col")
