"""Pool parts and label registries: their ``ingest.json`` models, readers and the table resolver."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Literal

import pyarrow as pa
import pyarrow.compute as pc

from segdata_spec.errors import ManifestNotFound, PinMismatch, SchemaValidationError
from segdata_spec.layout import INGEST_NAME, cache_path, pool_labels_prefix, pool_part_prefix
from segdata_spec.manifest import (
    EtlInfo,
    FileEntry,
    ImageStore,
    IngestRef,
    LabelMapping,
    Pin,
    SourceInfo,
    _Model,
    check_file_entry,
)
from segdata_spec.schema import IMAGES_TABLE, MAX_LISTED_IDS, POINTS_TABLE


class PartStats(_Model):
    """Counts over one part's tables, with the rows dropped while ingesting it."""

    n_images: int
    n_points: int
    image_bytes: int
    dropped: dict[str, int]


class IngestPart(_Model):
    """``ingest.json`` of one group's part; its sha256 is the part's ``IngestRef.sha256``."""

    schema_version: Literal[1]
    family: str
    group: str
    ingest_id: str
    kind: Literal["points", "dense"]
    image_store: ImageStore
    source: SourceInfo
    etl: EtlInfo
    files: dict[str, FileEntry]
    stats: PartStats
    created_at: datetime
    content_sha256: str


class SeedInfo(_Model):
    """The published version a registry was seeded from, with that version's dropped rows."""

    pin: Pin
    dropped: dict[str, int]


class LabelRegistry(_Model):
    """``ingest.json`` of one family's append-only label registry."""

    schema_version: Literal[1]
    family: str
    ingest_id: str
    files: dict[str, FileEntry]
    source: SourceInfo
    etl: EtlInfo
    created_at: datetime
    content_sha256: str
    label_mapping: LabelMapping | None = None
    seed: SeedInfo | None = None


def content_sha256(files: Mapping[str, FileEntry]) -> str:
    """Return the sha256 of a part's tables.

    The hashed text is one ``<name>:<sha256>`` line per file, sorted by name.
    """
    lines = "".join(f"{name}:{files[name].sha256}\n" for name in sorted(files))
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def _canonical_json(model: _Model | None) -> str:
    """Return ``model`` as JSON with sorted keys and compact separators; None is ``null``."""
    data = None if model is None else model.model_dump(mode="json")
    return json.dumps(data, sort_keys=True, separators=(",", ":"))


def registry_content_sha256(
    files: Mapping[str, FileEntry], label_mapping: LabelMapping | None, seed: SeedInfo | None
) -> str:
    """Return the sha256 of a registry's content: its tables, label mapping and seed.

    The lines are those of ``content_sha256``, then ``label_mapping:<json>`` and ``seed:<json>``,
    each value as sorted, compact JSON.
    """
    lines = "".join(f"{name}:{files[name].sha256}\n" for name in sorted(files))
    lines += f"label_mapping:{_canonical_json(label_mapping)}\nseed:{_canonical_json(seed)}\n"
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def ingest_id(created: datetime, content_sha: str) -> str:
    """Return ``YYYYMMDD-<content sha7>``, the id of an ingest created at ``created``."""
    return f"{created:%Y%m%d}-{content_sha[:7]}"


def _rows_by_id(registry: pa.Table) -> dict[int, dict[str, object]]:
    """Map each ``label_id`` to its row without ``name``.

    ``name`` is the one column a newer registry may change.
    """
    return {row.pop("label_id"): row for row in registry.drop_columns(["name"]).to_pylist()}


def _refuse_repeated_ids(registry: pa.Table, which: str) -> None:
    counts = pc.value_counts(registry.column("label_id")).to_pylist()
    repeated = sorted(row["values"] for row in counts if row["counts"] > 1)
    if repeated:
        raise SchemaValidationError(
            f"label registry: the {which} registry repeats label_ids {repeated[:MAX_LISTED_IDS]}"
        )


def check_registry_superset(prev: pa.Table, new: pa.Table, *, external_ids: bool = False) -> None:
    """Refuse a label registry ``new`` that does not extend ``prev``.

    Every ``prev`` id keeps its row, apart from ``name``, and every id ``new`` adds is above
    the largest ``prev`` id. With ``external_ids``, for a family whose ids an outside source
    assigns, an added id may be any id ``prev`` does not use.

    Raises:
        SchemaValidationError: Either registry repeats a ``label_id``, a ``prev`` id is missing
            from ``new`` or its row changed, or, without ``external_ids``, an added id is not
            above the largest ``prev`` id.
    """
    _refuse_repeated_ids(prev, "earlier")
    _refuse_repeated_ids(new, "newer")
    old_rows, new_rows = _rows_by_id(prev), _rows_by_id(new)
    missing = sorted(old_rows.keys() - new_rows.keys())
    if missing:
        raise SchemaValidationError(
            f"label registry: label_ids {missing[:MAX_LISTED_IDS]} are missing from the newer registry"
        )
    changed = sorted(i for i, row in old_rows.items() if new_rows[i] != row)
    if changed:
        raise SchemaValidationError(
            f"label registry: label_ids {changed[:MAX_LISTED_IDS]} changed more than their name"
        )
    if external_ids:
        return
    top = max(old_rows, default=0)
    low = sorted(i for i in new_rows.keys() - old_rows.keys() if i <= top)
    if low:
        raise SchemaValidationError(
            f"label registry: added label_ids {low[:MAX_LISTED_IDS]} are not above "
            f"the largest earlier id {top}"
        )


def _check_parts_agree(
    parts: Sequence[tuple[IngestPart, Mapping[str, pa.Table]]], kind: str
) -> None:
    identities = {(part.family, part.kind, part.image_store) for part, _ in parts}
    if len(identities) > 1 or any(part.kind != kind for part, _ in parts):
        raise SchemaValidationError(
            f"parts disagree on family, kind or image store, or differ from kind {kind!r}"
        )


def _concat_sorted(tables: Sequence[pa.Table], keys: Sequence[str]) -> pa.Table:
    """Concatenate ``tables`` and stable-sort by ``keys``, so ties keep their part order."""
    table = pa.concat_tables(tables)
    return table.take(
        pc.sort_indices(table, sort_keys=[(key, "ascending") for key in keys])
    ).combine_chunks()


def resolve_tables(
    parts: Sequence[tuple[IngestPart, Mapping[str, pa.Table]]],
    labels: pa.Table,
    kind: Literal["points", "dense"],
) -> tuple[pa.Table, pa.Table | None, pa.Table]:
    """Resolve a version's images, points and labels from its pool parts and label registry.

    Parts are concatenated in group order. Images are stable-sorted by ``image_id`` and points by
    ``(image_id, row, col)``. ``labels`` is returned whole, never filtered by the parts.

    Returns:
        The images, the points (None for a dense kind) and the labels.

    Raises:
        SchemaValidationError: The parts disagree on family, kind or image store, a part's kind
            is not ``kind``, or an ``image_id`` is in more than one part.
    """
    _check_parts_agree(parts, kind)
    ordered = sorted(parts, key=lambda item: item[0].group)
    images = _concat_sorted([tables[IMAGES_TABLE] for _, tables in ordered], ["image_id"])
    ids = images.column("image_id")
    if pc.count_distinct(ids).as_py() != images.num_rows:
        repeated = sorted(
            row["values"] for row in pc.value_counts(ids).to_pylist() if row["counts"] > 1
        )
        raise SchemaValidationError(
            f"image_ids {repeated[:MAX_LISTED_IDS]} are in more than one part"
        )
    points = None
    if kind == "points":
        points = _concat_sorted(
            [tables[POINTS_TABLE] for _, tables in ordered], ["image_id", "row", "col"]
        )
    return images, points, labels


def _find_ingest(dirs: Sequence[Path], bucket: str, prefix: str) -> tuple[Path, bytes]:
    for directory in dirs:
        path = cache_path(directory, bucket, prefix + INGEST_NAME)
        if path.is_file():
            return path.parent, path.read_bytes()
    searched = ", ".join(str(d) for d in dirs)
    raise ManifestNotFound(f"{prefix}{INGEST_NAME} is in none of: {searched}")


def _read_ingest_files(
    ingest_dir: Path, prefix: str, files: Mapping[str, FileEntry]
) -> dict[str, bytes]:
    blobs: dict[str, bytes] = {}
    for name, entry in files.items():
        path = ingest_dir / name
        blobs[name] = check_file_entry(
            entry, path.read_bytes() if path.is_file() else None, f"{prefix}{name}"
        )
    return blobs


def _read_pinned_ingest(
    dirs: Sequence[Path], bucket: str, prefix: str, sha256: str
) -> tuple[Path, bytes]:
    ingest_dir, data = _find_ingest(dirs, bucket, prefix)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise PinMismatch(f"{prefix}{INGEST_NAME} does not match its ref")
    return ingest_dir, data


def read_part(
    dirs: Sequence[Path], bucket: str, family: str, ref: IngestRef
) -> tuple[IngestPart, dict[str, bytes]]:
    """Read a part's ``ingest.json`` and files from the first of ``dirs`` that holds them.

    ``dirs`` are stage or cache roots laid out as ``<dir>/<bucket>/<key>``. ``ingest.json`` is
    checked against ``ref.sha256`` and each file against ``ingest.json``.

    Raises:
        ManifestNotFound: No directory holds the part's ``ingest.json``.
        PinMismatch: The ``ingest.json`` sha256 differs from ``ref.sha256``.
        ChecksumMismatch: A listed file is missing or its size or sha256 differs from its entry.
    """
    prefix = pool_part_prefix(family, ref.group, ref.ingest_id)
    part_dir, data = _read_pinned_ingest(dirs, bucket, prefix, ref.sha256)
    part = IngestPart.model_validate_json(data)
    return part, _read_ingest_files(part_dir, prefix, part.files)


def read_registry(
    dirs: Sequence[Path], bucket: str, family: str, ingest_id: str, sha256: str
) -> tuple[LabelRegistry, dict[str, bytes]]:
    """Read a label registry's ``ingest.json`` and files from the first of ``dirs`` holding it.

    ``ingest.json`` is checked against ``sha256`` and each file against ``ingest.json``.

    Raises:
        ManifestNotFound: No directory holds the registry's ``ingest.json``.
        PinMismatch: The ``ingest.json`` sha256 differs from ``sha256``.
        ChecksumMismatch: A listed file is missing or its size or sha256 differs from its entry.
    """
    prefix = pool_labels_prefix(family, ingest_id)
    registry_dir, data = _read_pinned_ingest(dirs, bucket, prefix, sha256)
    registry = LabelRegistry.model_validate_json(data)
    return registry, _read_ingest_files(registry_dir, prefix, registry.files)
