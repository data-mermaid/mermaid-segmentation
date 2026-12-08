"""Shared reading of the dense datasets staged from a pinned Hugging Face revision.

``pipelines/hf_dense_pool_ingest`` stages them: this module lists and batches the parquet shards,
checks each image and mask, builds the ``images.parquet`` rows and the labels, and keys changed
bytes as ``~<crc8>``.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi
from PIL import Image

from segdata_etl.common.copy_plan import ImageHeader
from segdata_etl.common.labels import resolve_taxonomy_name, taxonomy_name_index
from segdata_etl.common.s3_objects import (
    EXTENSIONS,
    image_size,
    md5_hex,
    sniff_media_type,
)
from segdata_spec.s3 import crc64nvme_b64
from segdata_spec.schema import LABEL_COUNTS_SCHEMA, LABELS_SCHEMA

BATCH_SIZE = 16
MASK_SUFFIX = "_label.png"

_PNG = "image/png"
# Pillow modes that decode to a 2-D integer array of label ids.
_ID_MODES = frozenset({"L", "P", "I;16", "I"})


@dataclass(frozen=True)
class RowInfo:
    """What identifies one source row: its group, file stem and the dataset-specific extras."""

    group: str
    stem: str
    source_name: str
    attrs: dict[str, str]


@dataclass(frozen=True)
class DenseSource:
    """A Hugging Face dataset and the dataset-specific reading of its rows and vocabulary."""

    dataset: str
    repo: str
    revision: str
    license: str
    citation: str
    vocab_file: str
    shard_dir: str  # every parquet under this directory must match shard_pattern
    shard_pattern: re.Pattern[str]  # group 1 is the split name the shard holds
    meta_columns: tuple[str, ...]
    parse_vocab: Callable[[bytes], dict[int, str]]
    describe: Callable[[Mapping[str, Any], str], RowInfo]
    assign_ids: Callable[[Sequence[RowInfo]], dict[tuple[str, str], str]]


def list_repo_files(repo: str, revision: str) -> list[str]:
    """List the files of the dataset repo ``repo`` at ``revision``."""
    return HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)


def shards_or_raise(files: Sequence[str], source: DenseSource) -> list[tuple[str, str]]:
    """Return the shards to stage, requiring at least one and no stray parquet in the shard dir.

    Raises:
        ValueError: No file matches the pattern, or a parquet under ``source.shard_dir`` does not.
    """
    shards = sorted((f, m.group(1)) for f in files if (m := source.shard_pattern.fullmatch(f)))
    if not shards:
        raise ValueError(f"no shard of {source.repo} matches {source.shard_pattern.pattern}")
    matched = {name for name, _ in shards}
    for name in sorted(files):
        if name.startswith(source.shard_dir) and name.endswith(".parquet") and name not in matched:
            raise ValueError(
                f"{name} is under {source.shard_dir} but does not match the shard pattern"
            )
    return shards


def read_header(image: bytes, mask: bytes) -> ImageHeader | None:
    """Return the header of the image, or None if it or the mask is unreadable.

    The image must be JPEG or PNG with a readable size and the mask must be PNG.
    """
    media_type = sniff_media_type(image)
    if media_type is None or sniff_media_type(mask) != _PNG:
        return None
    dims = image_size(image)
    return None if dims is None else ImageHeader(media_type, dims[0], dims[1])


class MaskInvalid(ValueError):
    """A mask cannot serve as a label map for its image."""


def label_pixel_counts(
    mask: bytes, size: tuple[int, int], vocab_ids: Collection[int]
) -> dict[int, int]:
    """Count mask pixels per native label, excluding 0; the check both dense builds share.

    The mask must match ``size`` (width, height), have a mode whose pixel values are label ids, and
    hold only ids in ``vocab_ids`` or 0.

    Raises:
        MaskInvalid: The mask is undecodable, mis-sized, not single-channel, or holds another id.
    """
    try:
        decoded = Image.open(io.BytesIO(mask))
        if decoded.size != size:
            raise MaskInvalid(
                f"mask size {decoded.size[0]}x{decoded.size[1]} differs from image size "
                f"{size[0]}x{size[1]}"
            )
        if decoded.mode not in _ID_MODES:
            raise MaskInvalid(f"mask mode {decoded.mode} does not hold label ids")
        values, counts = np.unique(np.asarray(decoded), return_counts=True)
    except OSError as exc:
        raise MaskInvalid(f"mask cannot be decoded: {exc}") from exc
    stray = sorted({int(v) for v in values} - set(vocab_ids) - {0})
    if stray:
        raise MaskInvalid(f"mask holds ids outside the vocabulary: {stray[:5]}")
    return {int(v): int(n) for v, n in zip(values, counts, strict=True) if v != 0}


def _object_fields(data: bytes) -> tuple[str, int, str]:
    return md5_hex(data), len(data), crc64nvme_b64(data)


def image_row(
    image_id: str,
    info: RowInfo,
    image: bytes,
    mask: bytes,
    header: ImageHeader,
) -> dict[str, Any]:
    """Build the ``images.parquet`` row; keys are relative to the dataset's image prefix."""
    etag, size, crc = _object_fields(image)
    mask_etag, mask_size, mask_crc = _object_fields(mask)
    return {
        "image_id": image_id,
        "key": f"{info.group}/{info.stem}.{EXTENSIONS[header.media_type]}",
        "etag": etag,
        "size": size,
        "crc64nvme": crc,
        "media_type": header.media_type,
        "width": header.width,
        "height": header.height,
        "group": info.group,
        "mask_key": f"{info.group}/{info.stem}{MASK_SUFFIX}",
        "mask_etag": mask_etag,
        "mask_size": mask_size,
        "mask_crc64nvme": mask_crc,
        "source_fingerprint": hashlib.sha256(image).hexdigest(),
        "source_name": info.source_name,
        "attrs": json.dumps(info.attrs, sort_keys=True),
    }


def batches(path: str, columns: Sequence[str]) -> Iterator[list[dict[str, Any]]]:
    """Yield the ``columns`` of the parquet file at ``path``, ``BATCH_SIZE`` rows at a time."""
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=list(columns)):
            yield batch.to_pylist()


def labels_table(vocab: Mapping[int, str], curated: pa.Table, attributes: pa.Table) -> pa.Table:
    """Join the vocabulary to the curated map on ``label_id`` and resolve targets in the taxonomy.

    A target found in ``attributes``, ignoring case, takes its canonical name and id; one not found
    keeps the curated value with a null id.

    Raises:
        ValueError: A curated row names a label the vocabulary does not, or spells it differently,
            or a vocabulary label has no curated row.
        AmbiguousTaxonomyName: A curated target matches more than one taxonomy name, ignoring case.
    """
    curated_rows = {r["label_id"]: r for r in curated.to_pylist()}
    for label_id, row in curated_rows.items():
        if vocab.get(label_id) != row["name"]:
            raise ValueError(
                f"curated label {label_id} is named {row['name']!r}; "
                f"the vocabulary has {vocab.get(label_id)!r}"
            )
    index = taxonomy_name_index(attributes)
    ids = sorted(vocab)
    absent = [i for i in ids if i not in curated_rows]
    if absent:
        raise ValueError(f"the curated map has no row for vocabulary label ids {absent}")
    targets = [curated_rows[i]["mermaid_benthic_attribute"] for i in ids]
    resolved = [
        (resolve_taxonomy_name(t, index) if t is not None else None) or (None, t) for t in targets
    ]
    return pa.table(
        {
            "label_id": ids,
            "name": [vocab[i] for i in ids],
            "mermaid_benthic_attribute_id": [attr_id for attr_id, _ in resolved],
            "mermaid_benthic_attribute": [name for _, name in resolved],
            "mermaid_growth_form": [None] * len(ids),
            "mapping_source": ["curated"] * len(ids),
        },
        schema=LABELS_SCHEMA,
    )


def label_counts_table(counts: Sequence[tuple[str, int, int]]) -> pa.Table:
    """Build ``stats/label_counts.parquet`` from ``(image_id, label_id, n)`` triples."""
    return pa.table(
        {
            "image_id": [c[0] for c in counts],
            "label_id": [c[1] for c in counts],
            "n": [c[2] for c in counts],
        },
        schema=LABEL_COUNTS_SCHEMA,
    )


def suffixed_image_key(row: Mapping[str, Any], suffix: str) -> str:
    """Return the row's image key with ``~<suffix>`` before its extension."""
    extension = PurePosixPath(row["key"]).suffix
    return f"{row['key'].removesuffix(extension)}~{suffix}{extension}"


def suffixed_mask_key(row: Mapping[str, Any], suffix: str) -> str:
    """Return the row's mask key with ``~<suffix>`` before ``MASK_SUFFIX``."""
    return f"{row['mask_key'].removesuffix(MASK_SUFFIX)}~{suffix}{MASK_SUFFIX}"
