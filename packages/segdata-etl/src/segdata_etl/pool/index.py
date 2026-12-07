"""A pool group's index, the keys new bytes are stored under, and a family's newest labels.

The index of a group is its latest part's images, keyed by image id. An ingest compares the bytes
it probes with the index: equal bytes keep the pooled key, and other bytes of a pooled or stored
image get a key suffixed with their CRC64NVME, so a published object is never replaced.
"""

from __future__ import annotations

import base64
import io
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from segdata_etl.common.s3_objects import head_with_checksum
from segdata_etl.common.versions import bare_fingerprints
from segdata_etl.pool.build import fetch_pool_objects
from segdata_etl.pool.stage import latest_registry
from segdata_spec import DATASET_BUCKET
from segdata_spec.layout import (
    INGEST_NAME,
    LABELS_DIR,
    cache_path,
    pool_labels_prefix,
    pool_part_prefix,
    pool_prefix,
)
from segdata_spec.manifest import IngestRef, manifest_sha256
from segdata_spec.pool import read_part, read_registry
from segdata_spec.schema import IMAGES_SCHEMA, IMAGES_TABLE, LABELS_TABLE

# Hex digits of the CRC64NVME that suffix the key of a pooled image whose bytes changed.
_CRC_SUFFIX_LENGTH = 8


@dataclass(frozen=True)
class PoolIndex:
    """One group's latest part, keyed by image id.

    Attributes:
        images: The part's images rows, verbatim.
        fingerprints: Each image's source fingerprint with its quotes stripped.
        objects: Each image's key, size and CRC64NVME.
    """

    images: pa.Table
    fingerprints: dict[str, str]
    objects: dict[str, tuple[str, int, str | None]]


def pool_index(images: pa.Table | None) -> PoolIndex:
    """Index ``images``, a group's latest images table; None indexes no image."""
    table = IMAGES_SCHEMA.empty_table() if images is None else images
    bare = bare_fingerprints(table)
    ids = [str(i) for i in table.column("image_id").to_pylist()]
    rows = table.select(["key", "size", "crc64nvme"]).to_pylist()
    return PoolIndex(
        images=table,
        fingerprints=dict(zip(ids, bare.column("source_fingerprint").to_pylist(), strict=True)),
        objects={i: (r["key"], r["size"], r["crc64nvme"]) for i, r in zip(ids, rows, strict=True)},
    )


def part_images(
    client: Any, stage_dir: Path, cache_dir: Path, family: str, ref: IngestRef | None
) -> pa.Table | None:
    """Return the images of ``family``'s part ``ref``, fetched into the cache unless staged.

    None for no ref.

    Raises:
        PinMismatch: The part's ``ingest.json`` differs from ``ref``.
        ChecksumMismatch: A part file differs from its ``ingest.json`` entry.
    """
    if ref is None:
        return None
    prefix = pool_part_prefix(family, ref.group, ref.ingest_id)
    fetch_pool_objects(client, stage_dir, cache_dir, prefix, ref.sha256)
    _, blobs = read_part((stage_dir, cache_dir), DATASET_BUCKET, family, ref)
    return pq.read_table(io.BytesIO(blobs[IMAGES_TABLE]))


def crc_suffix(crc64nvme_b64: str) -> str:
    """Return the first hex digits of a base64 CRC64NVME, the suffix of a changed image's key."""
    return base64.b64decode(crc64nvme_b64).hex()[:_CRC_SUFFIX_LENGTH]


def stored_matches(
    client: Any,
    rows: Sequence[Mapping[str, Any]],
    pooled: Mapping[str, tuple[str, int, str | None]],
    stored: frozenset[str],
    image_prefix: str,
) -> frozenset[str]:
    """Return the ids whose unsuffixed key in the image store holds the probed bytes.

    Only an id ``stored`` holds and ``pooled``, the latest part, lacks is checked, by a HEAD of
    ``image_prefix`` plus its unsuffixed key; equal bytes are an equal size and CRC64NVME.
    """
    matches = set()
    for row in rows:
        image_id = str(row["image_id"])
        if image_id in pooled or image_id not in stored:
            continue
        head = head_with_checksum(client, DATASET_BUCKET, image_prefix + row["key"])
        if head is not None and (head["ContentLength"], head.get("ChecksumCRC64NVME")) == (
            row["size"],
            row["crc64nvme"],
        ):
            matches.add(image_id)
    return frozenset(matches)


def assign_pool_keys(
    rows: Sequence[Mapping[str, Any]],
    pooled: Mapping[str, tuple[str, int, str | None]],
    stored: frozenset[str],
    matches: frozenset[str],
    make_key: Callable[[Mapping[str, Any], str], str],
) -> list[str]:
    """Return one key per probed row, such that a published object is never replaced.

    Bytes equal to the row of ``pooled``, the latest part, keep its key. An image ``pooled`` lacks
    keeps its unsuffixed ``key`` when ``stored``, the image store's ids, lacks it or ``matches``
    holds it. Any other image gets ``make_key(row, suffix)``, the suffix being the first hex
    digits of its CRC64NVME.
    """
    keys = []
    for row in rows:
        image_id = str(row["image_id"])
        held = pooled.get(image_id)
        if held is not None and (held[1], held[2]) == (row["size"], row["crc64nvme"]):
            keys.append(held[0])
        elif held is None and (image_id not in stored or image_id in matches):
            keys.append(row["key"])
        else:
            keys.append(make_key(row, crc_suffix(row["crc64nvme"])))
    return keys


def _staged_registry_refs(stage_dir: Path, family: str) -> list[tuple[str, str]]:
    root = cache_path(stage_dir, DATASET_BUCKET, f"{pool_prefix(family)}{LABELS_DIR}/")
    return [
        (path.parent.name, manifest_sha256(path.read_bytes()))
        for path in sorted(root.glob(f"*/{INGEST_NAME}"))
    ]


def previous_labels(client: Any, stage_dir: Path, cache_dir: Path, family: str) -> pa.Table | None:
    """Return the labels of the family's newest staged or published registry, or None."""
    refs = _staged_registry_refs(stage_dir, family)
    published = latest_registry(client, DATASET_BUCKET, family)
    if published is not None:
        fetch_pool_objects(
            client, stage_dir, cache_dir, pool_labels_prefix(family, published[0]), published[1]
        )
        refs.append(published)
    registries = [
        read_registry((stage_dir, cache_dir), DATASET_BUCKET, family, ingest, sha)
        for ingest, sha in refs
    ]
    if not registries:
        return None
    _, blobs = max(registries, key=lambda item: item[0].created_at)
    return pq.read_table(io.BytesIO(blobs[LABELS_TABLE]))
