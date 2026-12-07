"""A pool group's index, the keys new bytes are stored under, and a family's newest labels.

The index of a group holds, for each image id, the images row of the newest of the group's staged
and published parts that holds it. An ingest compares the bytes it probes with the index: equal bytes keep the pooled key, and other bytes of a pooled or stored
image get a key suffixed with their CRC64NVME, so a published object is never replaced.
"""

from __future__ import annotations

import base64
import io
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from segdata_etl.common.release import list_keys
from segdata_etl.common.s3_objects import head_with_checksum
from segdata_etl.common.versions import bare_fingerprints
from segdata_etl.pool.fetch import fetch_pool_objects
from segdata_etl.pool.stage import latest_registry
from segdata_spec import DATASET_BUCKET
from segdata_spec.layout import (
    INGEST_NAME,
    LABELS_DIR,
    cache_path,
    pool_group_prefix,
    pool_labels_prefix,
    pool_part_prefix,
    pool_prefix,
)
from segdata_spec.manifest import IngestRef, manifest_sha256
from segdata_spec.pool import read_part, read_registry
from segdata_spec.s3 import get_bytes
from segdata_spec.schema import IMAGES_SCHEMA, IMAGES_TABLE, LABELS_TABLE

# Hex digits of the CRC64NVME that suffix the key of a pooled image whose bytes changed.
_CRC_SUFFIX_LENGTH = 8
# A stored key's tail after its image id: an optional CRC suffix, then the extension.
_KEY_TAIL = re.compile(rf"(?:~[0-9a-f]{{{_CRC_SUFFIX_LENGTH}}})?\.[^./]+$")


@dataclass(frozen=True)
class PoolIndex:
    """One group's index: each image id's row from the newest part that holds it.

    Attributes:
        images: The indexed images rows, verbatim.
        fingerprints: Each image's source fingerprint with its quotes stripped.
        objects: Each image's key, size and CRC64NVME.
        published_keys: The image keys of the group's published parts, which the image store
            holds; a key only a staged part names still needs its copy.
    """

    images: pa.Table
    fingerprints: dict[str, str]
    objects: dict[str, tuple[str, int, str | None]]
    published_keys: frozenset[str]


def pool_index(images: pa.Table | None, published_keys: frozenset[str]) -> PoolIndex:
    """Index ``images``, one row per image id, of which ``published_keys`` are in the store.

    None indexes no image.
    """
    table = IMAGES_SCHEMA.empty_table() if images is None else images
    bare = bare_fingerprints(table)
    ids = [str(i) for i in table.column("image_id").to_pylist()]
    rows = table.select(["key", "size", "crc64nvme"]).to_pylist()
    return PoolIndex(
        images=table,
        fingerprints=dict(zip(ids, bare.column("source_fingerprint").to_pylist(), strict=True)),
        objects={i: (r["key"], r["size"], r["crc64nvme"]) for i, r in zip(ids, rows, strict=True)},
        published_keys=published_keys,
    )


def _group_refs(
    client: Any, stage_dir: Path, family: str, group: str
) -> list[tuple[IngestRef, bool]]:
    """Return the ref of every published and staged part of ``group``, and whether it is published.

    A part both staged and published takes the staged ``ingest.json``, which a read prefers.
    """
    prefix = pool_group_prefix(family, group)
    found: dict[str, str] = {}
    for key in sorted(list_keys(client, DATASET_BUCKET, prefix)):
        ingest, _, name = key[len(prefix) :].partition("/")
        if name == INGEST_NAME:
            found[ingest] = manifest_sha256(get_bytes(client, DATASET_BUCKET, key))
    published = frozenset(found)
    root = cache_path(stage_dir, DATASET_BUCKET, prefix)
    for path in sorted(root.glob(f"*/{INGEST_NAME}")):
        found[path.parent.name] = manifest_sha256(path.read_bytes())
    return [
        (IngestRef(group=group, ingest_id=i, sha256=sha), i in published)
        for i, sha in sorted(found.items())
    ]


def _newest_rows(tables: Sequence[pa.Table]) -> pa.Table:
    """Return each image id's row from the last of ``tables`` that holds it, in image_id order."""
    if not tables:
        return IMAGES_SCHEMA.empty_table()
    rows = pa.concat_tables([t.select(IMAGES_SCHEMA.names).cast(IMAGES_SCHEMA) for t in tables])
    positions = rows.select(["image_id"]).append_column(
        "position", pa.array(range(rows.num_rows), pa.int64())
    )
    last = positions.group_by("image_id").aggregate([("position", "max")])
    return rows.take(last.column("position_max")).sort_by("image_id")


def group_index(
    client: Any, stage_dir: Path, cache_dir: Path, family: str, group: str
) -> PoolIndex:
    """Index ``group`` over every staged and published part, each image id from its newest part.

    Parts are ordered by ``created_at``; a published part is fetched into ``cache_dir`` unless
    staged. A group with no part indexes no image. The published parts' image keys are the
    index's ``published_keys``.

    Raises:
        PinMismatch: A part's ``ingest.json`` changed between its listing and its read.
        ChecksumMismatch: A part file differs from its ``ingest.json`` entry.
    """
    parts = []
    published_keys: set[str] = set()
    for ref, published in _group_refs(client, stage_dir, family, group):
        prefix = pool_part_prefix(family, group, ref.ingest_id)
        fetch_pool_objects(client, stage_dir, cache_dir, prefix, ref.sha256)
        part, blobs = read_part((stage_dir, cache_dir), DATASET_BUCKET, family, ref)
        images = pq.read_table(io.BytesIO(blobs[IMAGES_TABLE]))
        if published:
            published_keys.update(images.column("key").to_pylist())
        parts.append((part.created_at, images))
    parts.sort(key=lambda item: item[0])
    return pool_index(_newest_rows([images for _, images in parts]), frozenset(published_keys))


def stored_ids(client: Any, image_prefix: str) -> frozenset[str]:
    """Return the image ids under ``image_prefix``: each key less its extension and CRC suffix."""
    return frozenset(
        _KEY_TAIL.sub("", key[len(image_prefix) :])
        for key in list_keys(client, DATASET_BUCKET, image_prefix)
    )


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

    Only an id ``stored`` holds and ``pooled``, the group index, lacks is checked, by a HEAD of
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

    Bytes equal to the row of ``pooled``, the group index, keep its key. An image ``pooled`` lacks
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
