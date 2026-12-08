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
from pathlib import Path, PurePosixPath
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from segdata_etl.common.release import list_keys
from segdata_etl.common.s3_objects import head_with_checksum
from segdata_etl.common.versions import bare_fingerprints
from segdata_etl.pool.fetch import fetch_pool_objects
from segdata_etl.pool.stage import newest_registry_with_sha
from segdata_spec import DATASET_BUCKET
from segdata_spec.layout import (
    INGEST_NAME,
    cache_path,
    pool_group_prefix,
    pool_labels_prefix,
    pool_part_prefix,
)
from segdata_spec.manifest import IngestRef, manifest_sha256
from segdata_spec.pool import read_part, read_registry
from segdata_spec.s3 import get_bytes
from segdata_spec.schema import IMAGES_SCHEMA, IMAGES_TABLE, LABELS_TABLE

# Hex digits of the CRC64NVME that suffix the key of a pooled image whose bytes changed.
_CRC_SUFFIX_LENGTH = 8
# A CRC suffix of a stored key, before an optional mask tail and the extension.
_CRC_SUFFIX = re.compile(rf"~[0-9a-f]{{{_CRC_SUFFIX_LENGTH}}}(?=(?:_mask|_label)?\.[^./]+$)")
_EXTENSION = re.compile(r"\.[^./]+$")
# The key, size and CRC64NVME columns of an images row's image.
IMAGE_COLUMNS = ("key", "size", "crc64nvme")
# The key, size and CRC64NVME columns of an images row's mask.
MASK_COLUMNS = ("mask_key", "mask_size", "mask_crc64nvme")


@dataclass(frozen=True)
class PoolIndex:
    """One group's index: each image id's row from the newest part that holds it.

    Attributes:
        images: The indexed images rows, verbatim.
        fingerprints: Each image's source fingerprint with its quotes stripped.
        objects: Each image's key, size and CRC64NVME.
        masks: Each masked image's mask key, size and CRC64NVME.
        published_keys: The image and mask keys of the group's published parts, which the image
            store holds; a key only a staged part names still needs its copy.
    """

    images: pa.Table
    fingerprints: dict[str, str]
    objects: dict[str, tuple[str, int, str | None]]
    masks: dict[str, tuple[str, int, str | None]]
    published_keys: frozenset[str]


def pool_index(table: pa.Table, published_keys: frozenset[str]) -> PoolIndex:
    """Index ``table``, the images rows with one row per image id, of which ``published_keys`` are in the store."""
    bare = bare_fingerprints(table)
    ids = [str(i) for i in table.column("image_id").to_pylist()]
    rows = table.select(["key", "size", "crc64nvme"]).to_pylist()
    masks = table.select(["mask_key", "mask_size", "mask_crc64nvme"]).to_pylist()
    return PoolIndex(
        images=table,
        fingerprints=dict(zip(ids, bare.column("source_fingerprint").to_pylist(), strict=True)),
        objects={i: (r["key"], r["size"], r["crc64nvme"]) for i, r in zip(ids, rows, strict=True)},
        masks={
            i: (m["mask_key"], m["mask_size"], m["mask_crc64nvme"])
            for i, m in zip(ids, masks, strict=True)
            if m["mask_key"] is not None
        },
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
    staged. A group with no part indexes no image. The published parts' image and mask keys are
    the index's ``published_keys``.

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
            published_keys.update(k for k in images.column("mask_key").to_pylist() if k is not None)
        parts.append((part.created_at, images))
    parts.sort(key=lambda item: item[0])
    return pool_index(_newest_rows([images for _, images in parts]), frozenset(published_keys))


def stored_ids(client: Any, image_prefix: str) -> frozenset[str]:
    """Return the stored keys under ``image_prefix``, each less its extension and CRC suffix.

    A key directly under the prefix gives its image id; a mask key keeps its ``_mask`` or
    ``_label`` tail, so ``g/a~0a1b2c3d_mask.png`` gives ``g/a_mask``.
    """
    return frozenset(
        _EXTENSION.sub("", _CRC_SUFFIX.sub("", key[len(image_prefix) :]))
        for key in list_keys(client, DATASET_BUCKET, image_prefix)
    )


def stored_matches(
    client: Any,
    rows: Sequence[Mapping[str, Any]],
    pooled: Mapping[str, tuple[str, int, str | None]],
    stored: frozenset[str],
    image_prefix: str,
    *,
    columns: tuple[str, str, str] = IMAGE_COLUMNS,
) -> frozenset[str]:
    """Return the ids whose unsuffixed key in the image store holds the probed bytes.

    ``columns`` name the key, size and CRC64NVME of the object compared, the image by default.
    Only an id ``stored`` holds and ``pooled``, the group index, lacks is checked, by a HEAD of
    ``image_prefix`` plus its unsuffixed key; equal bytes are an equal size and CRC64NVME.
    """
    candidates = match_candidates(rows, pooled, stored)
    heads = head_stored(client, image_prefix, [row[columns[0]] for row in candidates])
    return matched_ids(candidates, heads, columns=columns)


def match_candidates(
    rows: Sequence[Mapping[str, Any]],
    pooled: Mapping[str, tuple[str, int, str | None]],
    stored: frozenset[str],
) -> list[Mapping[str, Any]]:
    """Return the rows whose id ``stored`` holds and ``pooled`` lacks: the ones a HEAD must settle."""
    return [
        row for row in rows if str(row["image_id"]) not in pooled and str(row["image_id"]) in stored
    ]


def head_stored(
    client: Any, image_prefix: str, keys: Sequence[str]
) -> dict[str, tuple[int, str] | None]:
    """HEAD ``image_prefix`` plus each key; return its size and CRC64NVME, or None when absent."""
    heads: dict[str, tuple[int, str] | None] = {}
    for key in keys:
        head = head_with_checksum(client, DATASET_BUCKET, image_prefix + key)
        heads[key] = None if head is None else (head["ContentLength"], head["ChecksumCRC64NVME"])
    return heads


def matched_ids(
    candidates: Sequence[Mapping[str, Any]],
    heads: Mapping[str, tuple[int, str] | None],
    *,
    columns: tuple[str, str, str] = IMAGE_COLUMNS,
) -> frozenset[str]:
    """Return the candidate ids whose stored object has the row's size and CRC64NVME."""
    key_column, size_column, crc_column = columns
    return frozenset(
        str(row["image_id"])
        for row in candidates
        if heads[row[key_column]] == (row[size_column], row[crc_column])
    )


def assign_pool_keys(
    rows: Sequence[Mapping[str, Any]],
    pooled: Mapping[str, tuple[str, int, str | None]],
    stored: frozenset[str],
    matches: frozenset[str],
    make_key: Callable[[Mapping[str, Any], str], str],
    *,
    columns: tuple[str, str, str] = IMAGE_COLUMNS,
) -> list[str]:
    """Return one key per probed row, such that a published object is never replaced.

    ``columns`` name the row's key, size and CRC64NVME of the object keyed, the image by default;
    ``pooled`` holds the group index's objects of the same kind. Bytes equal to the row of
    ``pooled`` keep its key. An object ``pooled`` lacks keeps its unsuffixed key when ``stored``,
    the ids the image store holds it for, lacks the id or ``matches`` holds it. Any other object
    gets ``make_key(row, suffix)``, the suffix being the first hex digits of its CRC64NVME.
    """
    key_column, size_column, crc_column = columns
    keys = []
    for row in rows:
        image_id = str(row["image_id"])
        held = pooled.get(image_id)
        if held is not None and (held[1], held[2]) == (row[size_column], row[crc_column]):
            keys.append(held[0])
        elif held is None and (image_id not in stored or image_id in matches):
            keys.append(row[key_column])
        else:
            keys.append(make_key(row, base64.b64decode(row[crc_column]).hex()[:_CRC_SUFFIX_LENGTH]))
    return keys


def pool_keys(
    client: Any,
    rows: Sequence[Mapping[str, Any]],
    held: Mapping[str, tuple[str, int, str | None]],
    published: frozenset[str],
    stems: frozenset[str],
    prefix: str,
    make_key: Callable[[Mapping[str, Any], str], str],
    columns: tuple[str, str, str] = IMAGE_COLUMNS,
) -> tuple[list[str], set[str]]:
    """Key the object ``columns`` name of each row through the pool; return the keys and the pooled.

    ``stems`` are the image store's keys under ``prefix``, less extension and CRC suffix. A key is
    pooled when a published part names it or the image store holds the row's bytes there.
    """
    stored = stored_row_ids(rows, stems, columns=columns)
    matches = stored_matches(client, rows, held, stored, prefix, columns=columns)
    keys = assign_pool_keys(rows, held, stored, matches, make_key, columns=columns)
    return keys, pooled_keys(rows, keys, published, matches)


def stored_row_ids(
    rows: Sequence[Mapping[str, Any]],
    stems: frozenset[str],
    *,
    columns: tuple[str, str, str] = IMAGE_COLUMNS,
) -> frozenset[str]:
    """Return the ids of the rows whose unsuffixed key, less its extension, is one of ``stems``."""
    return frozenset(
        str(row["image_id"])
        for row in rows
        if PurePosixPath(row[columns[0]]).with_suffix("").as_posix() in stems
    )


def pooled_keys(
    rows: Sequence[Mapping[str, Any]],
    keys: Sequence[str],
    published: frozenset[str],
    matches: frozenset[str],
) -> set[str]:
    """Return the keys a published part names or whose stored bytes ``matches`` says are equal."""
    return {
        key
        for row, key in zip(rows, keys, strict=True)
        if key in published or str(row["image_id"]) in matches
    }


def previous_labels(client: Any, stage_dir: Path, cache_dir: Path, family: str) -> pa.Table | None:
    """Return the labels of the family's newest staged or published registry, or None."""
    newest = newest_registry_with_sha(client, stage_dir, DATASET_BUCKET, family)
    if newest is None:
        return None
    registry, sha = newest
    fetch_pool_objects(
        client, stage_dir, cache_dir, pool_labels_prefix(family, registry.ingest_id), sha
    )
    _, blobs = read_registry(
        (stage_dir, cache_dir), DATASET_BUCKET, family, registry.ingest_id, sha
    )
    return pq.read_table(io.BytesIO(blobs[LABELS_TABLE]))
