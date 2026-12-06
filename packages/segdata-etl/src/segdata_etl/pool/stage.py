"""Stage pool parts and label registries once per content, and find the latest published ingests.

A part whose tables, or a registry whose labels, label mapping and seed, match an ingest already
staged or published reuses that ingest: identical content never gets a second ingest_id.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from itertools import chain
from pathlib import Path
from typing import Any, Literal, TypeVar

import pyarrow as pa

from segdata_etl.common.release import list_keys
from segdata_spec import stage as spec_stage
from segdata_spec.git import Publishable
from segdata_spec.layout import (
    INGEST_NAME,
    LABELS_DIR,
    cache_path,
    pool_group_prefix,
    pool_prefix,
)
from segdata_spec.manifest import (
    FileEntry,
    ImageStore,
    IngestRef,
    LabelMapping,
    SourceInfo,
    manifest_sha256,
)
from segdata_spec.pool import (
    IngestPart,
    LabelRegistry,
    SeedInfo,
    content_sha256,
    registry_content_sha256,
)
from segdata_spec.s3 import get_bytes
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


def find_ingest(
    client: Any, stage_dir: Path, bucket: str, family: str, group: str, content_sha: str
) -> IngestRef | None:
    """Return the ref of the part of ``group`` staged or published with ``content_sha``, else None.

    Raises:
        ValueError: ``family`` or ``group`` is not a lowercase key segment.
    """
    found = _find_by_content(
        client, stage_dir, bucket, pool_group_prefix(family, group), IngestPart, content_sha
    )
    if found is None:
        return None
    part, sha = found
    return IngestRef(group=group, ingest_id=part.ingest_id, sha256=sha)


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
) -> IngestRef:
    """Stage one group's part, or return the ref of the part already staged or published with its content.

    Raises:
        ValueError: ``family`` or ``group`` is not a lowercase key segment.
        SchemaValidationError: A table fails its schema.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes.
    """
    existing = find_ingest(
        client,
        stage_dir,
        bucket,
        family,
        group,
        content_sha256(_file_entries(part_tables, DATASET_TABLES)),
    )
    if existing is not None:
        return existing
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
    return ref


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
    repo: Publishable,
) -> tuple[str, str]:
    """Stage a family's label registry, or reuse the one staged or published with its content.

    The content is ``labels``, ``label_mapping`` and ``seed``: a registry differing in any of them
    is staged anew.

    Returns:
        The registry's ingest_id and the sha256 of its ``ingest.json``.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
        SchemaValidationError: ``labels`` fails its schema.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes.
    """
    files = _file_entries({LABELS_TABLE: labels}, {LABELS_TABLE: LABELS_SCHEMA})
    content = registry_content_sha256(files, label_mapping, seed)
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
        repo=repo,
    )
    return registry.ingest_id, sha


def _published(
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
    parts, _ = _published(client, bucket, family)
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
    _, registries = _published(client, bucket, family)
    if not registries:
        return None
    registry, sha = max(registries, key=lambda item: item[0].created_at)
    return registry.ingest_id, sha
