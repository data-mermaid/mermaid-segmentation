"""Stage pool parts and label registries once per content, and find the latest published ingests.

A part whose tables match its group's newest part, staged or published, reuses that part; any
other part is staged, even when an older part holds the same tables, so the group's
latest part is always its current content. A registry whose labels, label mapping, seed and
taxonomy match a registry already staged or published reuses it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from typing import Any, Literal, TypeVar

import pyarrow as pa

from segdata_etl.common.release import list_keys
from segdata_spec import stage as spec_stage
from segdata_spec.errors import ObjectExists
from segdata_spec.git import Publishable
from segdata_spec.layout import (
    INGEST_NAME,
    LABELS_DIR,
    cache_path,
    pool_group_prefix,
    pool_part_prefix,
    pool_prefix,
)
from segdata_spec.manifest import (
    FileEntry,
    ImageStore,
    IngestRef,
    LabelMapping,
    Pin,
    SourceInfo,
    manifest_sha256,
)
from segdata_spec.pool import (
    IngestPart,
    LabelRegistry,
    SeedInfo,
    content_sha256,
    ingest_id,
    registry_content_sha256,
)
from segdata_spec.s3 import exists, get_bytes
from segdata_spec.schema import DATASET_TABLES, LABELS_SCHEMA, LABELS_TABLE, conform

_Ingest = TypeVar("_Ingest", IngestPart, LabelRegistry)


def _file_entries(
    tables: Mapping[str, pa.Table], schemas: Mapping[str, pa.Schema]
) -> dict[str, FileEntry]:
    """Return the file entries the spec writers give ``tables`` once conformed to ``schemas``."""
    files: dict[str, FileEntry] = {}
    for name, table in tables.items():
        conformed = conform(table, schemas[name])
        data = spec_stage.table_bytes(conformed)
        files[name] = FileEntry(
            sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), rows=conformed.num_rows
        )
    return files


def _ingest_keys(client: Any, bucket: str, prefix: str) -> list[str]:
    """Return the published ``<prefix><ingest_id>/ingest.json`` keys, in key order."""
    return sorted(
        key
        for key in list_keys(client, bucket, prefix)
        if key.endswith("/" + INGEST_NAME) and key[len(prefix) :].count("/") == 1
    )


def _find_by_content(
    client: Any,
    stage_dir: Path,
    bucket: str,
    prefix: str,
    model: type[_Ingest],
    content_sha: str,
) -> tuple[_Ingest, str] | None:
    """Return the ingest under ``prefix`` whose content is ``content_sha``, and its ``ingest.json`` sha256.

    The stage dir is searched before the bucket.
    """
    root = cache_path(stage_dir, bucket, prefix)
    staged = (p.read_bytes() for p in sorted(root.glob(f"*/{INGEST_NAME}")))
    published = (get_bytes(client, bucket, k) for k in _ingest_keys(client, bucket, prefix))
    for data in chain(staged, published):
        ingest = model.model_validate_json(data)
        if ingest.content_sha256 == content_sha:
            return ingest, manifest_sha256(data)
    return None


def _newest(parts: list[tuple[IngestPart, str]]) -> tuple[IngestPart, str] | None:
    return max(parts, key=lambda item: item[0].created_at, default=None)


def _parsed(data: bytes) -> tuple[IngestPart, str]:
    return IngestPart.model_validate_json(data), manifest_sha256(data)


def _newest_staged_part(
    stage_dir: Path, bucket: str, family: str, group: str
) -> tuple[IngestPart, str] | None:
    """Return the group's staged part with the latest ``created_at`` and its sha256, else None."""
    root = cache_path(stage_dir, bucket, pool_group_prefix(family, group))
    return _newest([_parsed(p.read_bytes()) for p in sorted(root.glob(f"*/{INGEST_NAME}"))])


def _latest_published_part(
    client: Any, bucket: str, family: str, group: str
) -> tuple[IngestPart, str] | None:
    """Return the group's published part with the latest ``created_at`` and its sha256, else None."""
    prefix = pool_group_prefix(family, group)
    keys = _ingest_keys(client, bucket, prefix)
    return _newest([_parsed(get_bytes(client, bucket, key)) for key in keys])


def _refuse_taken_id(
    client: Any, stage_dir: Path, bucket: str, family: str, group: str, ingest: str
) -> None:
    """Refuse a new part whose ``ingest`` id another staged or published part of ``group`` holds.

    Raises:
        ObjectExists: ``ingest`` is staged or published for ``group``.
    """
    key = pool_part_prefix(family, group, ingest) + INGEST_NAME
    if cache_path(stage_dir, bucket, key).is_file() or exists(client, bucket, key):
        raise ObjectExists(
            f"group {group}: ingest_id {ingest} is already held by an older part with the same "
            "content created the same day; stage this part on another day"
        )


def stage_group_part(
    client: Any,
    stage_dir: Path,
    *,
    bucket: str,
    family: str,
    group: str,
    kind: Literal["points", "dense"],
    part_tables: Mapping[str, pa.Table],
    image_store: ImageStore,
    source: SourceInfo,
    etl_package: str,
    etl_command: str,
    dropped: Mapping[str, int] | None = None,
    repo: Publishable,
) -> tuple[IngestRef, bool]:
    """Stage one group's part, or return the group's newest part when it has the same content.

    The newest part is the one with the latest ``created_at`` among the staged and the published
    parts. Only it is compared: an older part with the same content does not stop a new part, so
    the group's newest part is always ``part_tables``.

    Returns:
        The part's ref, and True when this call staged it, False when it reused a part.

    Raises:
        ValueError: ``family`` is not a lowercase key segment, or ``group`` not a group segment.
        SchemaValidationError: A table fails its schema.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes, or the new part's
            ingest_id is already held by an older part of ``group`` created the same day.
    """
    content = content_sha256(_file_entries(part_tables, DATASET_TABLES))
    candidates = (
        _newest_staged_part(stage_dir, bucket, family, group),
        _latest_published_part(client, bucket, family, group),
    )
    newest = _newest([found for found in candidates if found is not None])
    if newest is not None and newest[0].content_sha256 == content:
        return IngestRef(group=group, ingest_id=newest[0].ingest_id, sha256=newest[1]), False
    _refuse_taken_id(
        client, stage_dir, bucket, family, group, ingest_id(datetime.now(UTC), content)
    )
    _, ref = spec_stage.stage_part(
        stage_dir,
        bucket=bucket,
        family=family,
        group=group,
        kind=kind,
        part_tables=part_tables,
        image_store=image_store,
        source=source,
        etl_package=etl_package,
        etl_command=etl_command,
        dropped=dropped,
        repo=repo,
    )
    return ref, True


def stage_registry(
    client: Any,
    stage_dir: Path,
    *,
    bucket: str,
    family: str,
    labels: pa.Table,
    source: SourceInfo,
    etl_package: str,
    etl_command: str,
    label_mapping: LabelMapping | None = None,
    seed: SeedInfo | None = None,
    taxonomy: Pin | None = None,
    repo: Publishable,
) -> tuple[str, str]:
    """Stage a family's label registry, or reuse the one staged or published with its content.

    The content is ``labels``, ``label_mapping``, ``seed`` and ``taxonomy``: a registry differing
    in any of them is staged anew.

    Returns:
        The registry's ingest_id and the sha256 of its ``ingest.json``.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
        SchemaValidationError: ``labels`` fails its schema.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes.
    """
    files = _file_entries({LABELS_TABLE: labels}, {LABELS_TABLE: LABELS_SCHEMA})
    content = registry_content_sha256(files, label_mapping, seed, taxonomy)
    prefix = f"{pool_prefix(family)}{LABELS_DIR}/"
    found = _find_by_content(client, stage_dir, bucket, prefix, LabelRegistry, content)
    if found is not None:
        return found[0].ingest_id, found[1]
    registry, sha = spec_stage.stage_registry(
        stage_dir,
        bucket=bucket,
        family=family,
        labels=labels,
        source=source,
        etl_package=etl_package,
        etl_command=etl_command,
        label_mapping=label_mapping,
        seed=seed,
        taxonomy=taxonomy,
        repo=repo,
    )
    return registry.ingest_id, sha


def published_ingests(
    client: Any, bucket: str, family: str
) -> tuple[list[tuple[IngestPart, str]], list[tuple[LabelRegistry, str]]]:
    """Read every published part and registry of ``family``, each with its ``ingest.json`` sha256."""
    prefix = pool_prefix(family)
    parts: list[tuple[IngestPart, str]] = []
    registries: list[tuple[LabelRegistry, str]] = []
    for key in list_keys(client, bucket, prefix):
        segments = key[len(prefix) :].split("/")
        if len(segments) != 3 or segments[2] != INGEST_NAME:
            continue
        data = get_bytes(client, bucket, key)
        if segments[0] == LABELS_DIR:
            registries.append((LabelRegistry.model_validate_json(data), manifest_sha256(data)))
        else:
            parts.append((IngestPart.model_validate_json(data), manifest_sha256(data)))
    return parts, registries


def latest_ingests(client: Any, bucket: str, family: str) -> list[IngestRef]:
    """Return the ref of each group's published part with the latest ``created_at``, by group.

    Label registries are not groups; ``latest_registry`` picks among them.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
    """
    parts, _ = published_ingests(client, bucket, family)
    latest: dict[str, tuple[IngestPart, str]] = {}
    for part, sha in parts:
        held = latest.get(part.group)
        if held is None or part.created_at > held[0].created_at:
            latest[part.group] = (part, sha)
    return [
        IngestRef(group=group, ingest_id=part.ingest_id, sha256=sha)
        for group, (part, sha) in sorted(latest.items())
    ]


def latest_registry(client: Any, bucket: str, family: str) -> tuple[str, str] | None:
    """Return the ingest_id and ``ingest.json`` sha256 of the latest published label registry.

    Returns None when ``family`` has no published registry.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
    """
    _, registries = published_ingests(client, bucket, family)
    if not registries:
        return None
    registry, sha = max(registries, key=lambda item: item[0].created_at)
    return registry.ingest_id, sha
