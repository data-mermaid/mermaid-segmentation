"""The shared reading of the Hugging Face dense datasets: shard checks, image and mask checks, labels."""

from __future__ import annotations

import io

import numpy as np
import pyarrow as pa
import pytest
from PIL import Image

from segdata_etl.common.copy_plan import ImageHeader
from segdata_etl.datasets import coralscapes_v2
from segdata_etl.datasets.hf_dense import (
    MaskInvalid,
    label_pixel_counts,
    labels_table,
    read_header,
    shards_or_raise,
)

from .conftest import jpeg, png
from .hf_helpers import mask_png

GIF = b"GIF89a-not-supported"
VOCAB = {1: "alpha", 2: "beta", 7: "gamma", 9: "delta"}
VOCAB_IDS = frozenset(VOCAB)
# 4x3 mask: label 0 x5, label 2 x4, label 7 x3.
PIXELS = [0, 0, 0, 0, 0, 2, 2, 2, 2, 7, 7, 7]
ATTRIBUTES = pa.table({"id": ["ba-hc", "ba-sand"], "name": ["Hard coral", "Sand"]})


def _curated(rows: list[tuple[int, str, str | None]]) -> pa.Table:
    return pa.table(
        {
            "label_id": pa.array([r[0] for r in rows], pa.int32()),
            "name": [r[1] for r in rows],
            "mermaid_benthic_attribute": [r[2] for r in rows],
        }
    )


# Label 1 resolves in ATTRIBUTES, 2 and 9 have no target and 7 targets a name ATTRIBUTES lacks.
CURATED = _curated(
    [(1, "alpha", "hard coral"), (2, "beta", None), (7, "gamma", "unobtainium"), (9, "delta", None)]
)


def test_shards_are_the_matching_files_in_name_order_with_their_split() -> None:
    files = [
        "instances/train-00001-of-00002.parquet",
        "id2label.json",
        "instances/test-00000-of-00001.parquet",
        "instances/train-00000-of-00002.parquet",
        "data/train-00000-of-00001.parquet",
    ]

    assert shards_or_raise(files, coralscapes_v2.SOURCE) == [
        ("instances/test-00000-of-00001.parquet", "test"),
        ("instances/train-00000-of-00002.parquet", "train"),
        ("instances/train-00001-of-00002.parquet", "train"),
    ]


def test_a_listing_without_a_matching_shard_is_refused() -> None:
    with pytest.raises(ValueError, match="no shard"):
        shards_or_raise(["data/train-00000-of-00001.parquet"], coralscapes_v2.SOURCE)


def test_a_parquet_in_the_shard_directory_that_misses_the_pattern_is_refused() -> None:
    files = ["instances/train-00000-of-00001.parquet", "instances/val-00000-of-00001.parquet"]

    with pytest.raises(ValueError, match="instances/val-00000-of-00001.parquet"):
        shards_or_raise(files, coralscapes_v2.SOURCE)


def test_read_header_reads_a_jpeg_or_png_image_with_a_png_mask() -> None:
    mask = mask_png(PIXELS, 4, 3)

    assert read_header(jpeg(4, 3), mask) == ImageHeader("image/jpeg", 4, 3)
    assert read_header(png(3, 2), mask) == ImageHeader("image/png", 3, 2)


def test_read_header_refuses_an_unsupported_image() -> None:
    assert read_header(GIF, mask_png(PIXELS, 4, 3)) is None


def test_read_header_refuses_a_mask_that_is_not_png() -> None:
    assert read_header(jpeg(4, 3), jpeg(4, 3)) is None


def test_label_pixel_counts_count_each_label_but_zero() -> None:
    assert label_pixel_counts(mask_png(PIXELS, 4, 3), (4, 3), VOCAB_IDS) == {2: 4, 7: 3}


def test_a_mask_holding_the_largest_vocabulary_id_is_counted() -> None:
    assert label_pixel_counts(mask_png([0, 9] * 6, 4, 3), (4, 3), VOCAB_IDS) == {9: 6}


def test_a_sixteen_bit_mask_of_vocabulary_ids_is_counted() -> None:
    buf = io.BytesIO()
    Image.fromarray(np.array([[0, 2, 7, 7]] * 3, dtype=np.uint16)).save(buf, format="PNG")

    assert label_pixel_counts(buf.getvalue(), (4, 3), VOCAB_IDS) == {2: 3, 7: 6}


def test_a_mask_whose_size_differs_from_the_image_is_invalid() -> None:
    with pytest.raises(MaskInvalid, match="differs from image size 5x3"):
        label_pixel_counts(mask_png(PIXELS, 4, 3), (5, 3), VOCAB_IDS)


def test_an_rgb_mask_is_invalid() -> None:
    with pytest.raises(MaskInvalid, match="mode RGB"):
        label_pixel_counts(png(4, 3), (4, 3), VOCAB_IDS)


def test_a_mask_value_outside_the_vocabulary_is_invalid() -> None:
    with pytest.raises(MaskInvalid, match=r"\[8\]"):
        label_pixel_counts(mask_png([0, 8] * 6, 4, 3), (4, 3), VOCAB_IDS)


def test_labels_join_the_curated_map_and_resolve_targets_in_the_taxonomy() -> None:
    labels = {r["label_id"]: r for r in labels_table(VOCAB, CURATED, ATTRIBUTES).to_pylist()}

    assert labels[1] == {
        "label_id": 1,
        "name": "alpha",
        "mermaid_benthic_attribute_id": "ba-hc",
        "mermaid_benthic_attribute": "Hard coral",
        "mermaid_growth_form": None,
        "mapping_source": "curated",
    }
    assert (labels[2]["mermaid_benthic_attribute"], labels[2]["mermaid_benthic_attribute_id"]) == (
        None,
        None,
    )
    assert (labels[9]["name"], labels[9]["mermaid_benthic_attribute"]) == ("delta", None)


def test_a_target_absent_from_the_taxonomy_keeps_its_curated_value_with_a_null_id() -> None:
    labels = {r["label_id"]: r for r in labels_table(VOCAB, CURATED, ATTRIBUTES).to_pylist()}

    assert labels[7]["mermaid_benthic_attribute"] == "unobtainium"
    assert labels[7]["mermaid_benthic_attribute_id"] is None


def test_a_curated_name_disagreeing_with_the_vocabulary_is_refused() -> None:
    with pytest.raises(ValueError, match="alpha"):
        labels_table(VOCAB, _curated([(1, "wrong", "x")]), ATTRIBUTES)


def test_a_vocabulary_id_missing_from_the_curated_map_is_refused() -> None:
    curated = _curated([(1, "alpha", "hard coral"), (2, "beta", None), (7, "gamma", "x")])

    with pytest.raises(ValueError, match=r"no row for vocabulary label ids \[9\]"):
        labels_table(VOCAB, curated, ATTRIBUTES)
