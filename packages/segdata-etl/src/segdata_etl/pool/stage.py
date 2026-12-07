"""Stage pool parts and label registries once per content, and find the latest published ingests.

A part whose tables, kind and image store match its group's newest part, staged or published,
reuses that part; any other part is staged, even when an older part holds the same tables, so
the group's latest part is always its current content. A registry is staged the same way against the
family's newest registry: its labels, label mapping, seed, taxonomy, parts and dropped counts
decide whether it is reused.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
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
from segdata_spec.schema import DATASET_TABLES, LABELS_SCHEMA, LABELS_TABLE, MAX_LISTED_IDS, conform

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


def _newest(found: list[tuple[_Ingest, str]]) -> tuple[_Ingest, str] | None:
    return max(found, key=lambda item: item[0].created_at, default=None)


def _parsed(data: bytes, model: type[_Ingest]) -> tuple[_Ingest, str]:
    return model.model_validate_json(data), manifest_sha256(data)


def _newest_staged(
    stage_dir: Path, bucket: str, prefix: str, model: type[_Ingest]
) -> tuple[_Ingest, str] | None:
    """Return the staged ingest under ``prefix`` with the latest ``created_at`` and its sha256."""
    root = cache_path(stage_dir, bucket, prefix)
    return _newest([_parsed(p.read_bytes(), model) for p in sorted(root.glob(f"*/{INGEST_NAME}"))])


def _latest_published(
    client: Any, bucket: str, prefix: str, model: type[_Ingest]
) -> tuple[_Ingest, str] | None:
    """Return the published ingest under ``prefix`` with the latest ``created_at`` and its sha256."""
    keys = _ingest_keys(client, bucket, prefix)
    return _newest([_parsed(get_bytes(client, bucket, key), model) for key in keys])


def _newest_ingest(
    client: Any, stage_dir: Path, bucket: str, prefix: str, model: type[_Ingest]
) -> tuple[_Ingest, str] | None:
    """Return the newest staged or published ingest under ``prefix`` and its ``ingest.json`` sha256."""
    candidates = (
        _newest_staged(stage_dir, bucket, prefix, model),
        _latest_published(client, bucket, prefix, model),
    )
    return _newest([found for found in candidates if found is not None])


def _refuse_taken_id(client: Any, stage_dir: Path, bucket: str, prefix: str, ingest: str) -> None:
    """Refuse a new ingest whose ``ingest`` id another staged or published ingest under ``prefix`` holds.

    Raises:
        ObjectExists: ``ingest`` is staged or published under ``prefix``.
    """
    key = f"{prefix}{ingest}/{INGEST_NAME}"
    if cache_path(stage_dir, bucket, key).is_file() or exists(client, bucket, key):
        raise ObjectExists(
            f"{prefix}: ingest_id {ingest} is already held by an older ingest with the same "
            "content created the same day; stage this one on another day"
        )


@dataclass(frozen=True)
class PartPlan:
    """What staging a group's part does: reuse the newest part, or write a new one.

    ``reused`` holds the newest part's ref when it has the same tables, kind and image store,
    else None.
    ``ingest_id`` is the id the part has either way; ``created_at`` is the new part's time.
    """

    ingest_id: str
    created_at: datetime
    reused: IngestRef | None


def plan_group_part(
    client: Any,
    stage_dir: Path,
    *,
    bucket: str,
    family: str,
    group: str,
    kind: Literal["points", "dense"],
    part_tables: Mapping[str, pa.Table],
    image_store: ImageStore,
    dropped: Mapping[str, int],
    created_at: datetime | None = None,
) -> PartPlan:
    """Decide, without writing, whether a group's part is reused and what its ingest_id is.

    The newest part is the one with the latest ``created_at`` among the staged and the published
    parts. Only it is compared, on its content (tables and ``dropped``), ``kind`` and
    ``image_store``: an older part with the same content does not stop a new part, so the group's
    newest part is always ``part_tables`` under ``image_store``. A reused part keeps the ``source``
    and ``etl`` of the ingest that staged it. A new part is created at ``created_at``, which
    defaults to now.

    Raises:
        ValueError: ``family`` is not a lowercase key segment, or ``group`` not a group segment.
        SchemaValidationError: A table fails its schema.
        ObjectExists: The new part's ingest_id is already held by an older part of ``group``
            created the same day.
    """
    content = content_sha256(_file_entries(part_tables, DATASET_TABLES), dropped)
    prefix = pool_group_prefix(family, group)
    newest = _newest_ingest(client, stage_dir, bucket, prefix, IngestPart)
    if newest is not None and (
        newest[0].content_sha256,
        newest[0].kind,
        newest[0].image_store,
    ) == (content, kind, image_store):
        reused = IngestRef(group=group, ingest_id=newest[0].ingest_id, sha256=newest[1])
        return PartPlan(ingest_id=reused.ingest_id, created_at=newest[0].created_at, reused=reused)
    created = datetime.now(UTC) if created_at is None else created_at
    new_id = ingest_id(created, content)
    _refuse_taken_id(client, stage_dir, bucket, prefix, new_id)
    return PartPlan(ingest_id=new_id, created_at=created, reused=None)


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
    created_at: datetime | None = None,
    repo: Publishable,
) -> tuple[IngestRef, bool]:
    """Stage one group's part, or return the group's newest part when it has the same content and store.

    See :func:`plan_group_part` for the reuse rule; a new part is created at ``created_at``,
    which defaults to now.

    Returns:
        The part's ref, and True when this call staged it, False when it reused a part.

    Raises:
        ValueError: ``family`` is not a lowercase key segment, or ``group`` not a group segment.
        SchemaValidationError: A table fails its schema.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes, or the new part's
            ingest_id is already held by an older part of ``group`` created the same day.
    """
    plan = plan_group_part(
        client,
        stage_dir,
        bucket=bucket,
        family=family,
        group=group,
        kind=kind,
        part_tables=part_tables,
        image_store=image_store,
        dropped=dropped or {},
        created_at=created_at,
    )
    if plan.reused is not None:
        return plan.reused, False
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
        created_at=plan.created_at,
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
    parts: Mapping[str, str] | None = None,
    dropped: Mapping[str, int] | None = None,
    repo: Publishable,
) -> tuple[str, str]:
    """Stage a family's label registry, or return the family's newest registry when it has the same content.

    The newest registry is the one with the latest ``created_at`` among the staged and the
    published registries. Only it is compared: an older registry with the same content does not
    stop a new one. The content is ``labels``, ``label_mapping``, ``seed``, ``taxonomy``, ``parts``
    and ``dropped``; a registry differing in any of them is staged anew.

    Returns:
        The registry's ingest_id and the sha256 of its ``ingest.json``.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
        SchemaValidationError: ``labels`` fails its schema.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes, or the new registry's
            ingest_id is already held by an older registry created the same day.
    """
    files = _file_entries({LABELS_TABLE: labels}, {LABELS_TABLE: LABELS_SCHEMA})
    content = registry_content_sha256(files, label_mapping, seed, taxonomy, parts, dropped)
    prefix = f"{pool_prefix(family)}{LABELS_DIR}/"
    newest = _newest_ingest(client, stage_dir, bucket, prefix, LabelRegistry)
    if newest is not None and newest[0].content_sha256 == content:
        return newest[0].ingest_id, newest[1]
    created_at = datetime.now(UTC)
    _refuse_taken_id(client, stage_dir, bucket, prefix, ingest_id(created_at, content))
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
        parts=parts,
        dropped=dropped,
        created_at=created_at,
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


def held_groups(client: Any, stage_dir: Path, bucket: str, family: str) -> dict[str, str]:
    """Return the family's groups with a staged or published part, keyed by casefolded name."""
    prefix = pool_prefix(family)
    staged = cache_path(stage_dir, bucket, prefix).glob(f"*/*/{INGEST_NAME}")
    held = {path.parent.parent.name for path in staged} | {
        key[len(prefix) :].split("/")[0]
        for key in list_keys(client, bucket, prefix)
        if key.endswith("/" + INGEST_NAME) and key[len(prefix) :].count("/") == 2
    }
    return {group.casefold(): group for group in held - {LABELS_DIR}}


def refuse_case_variants(held: Mapping[str, str], family: str, groups: Iterable[str]) -> None:
    """Refuse a group of ``groups`` that differs only by case from a group of ``held_groups``.

    Raises:
        ValueError: A group equals a held group ignoring case, but not exactly; both are named.
    """
    variants = sorted(
        (held[group.casefold()], group)
        for group in groups
        if held.get(group.casefold(), group) != group
    )
    if variants:
        raise ValueError(
            f"pool {family}: groups differ only by case from the pool's (pool, new): "
            f"{variants[:MAX_LISTED_IDS]}"
        )


def newest_registry_with_sha(
    client: Any, stage_dir: Path, bucket: str, family: str
) -> tuple[LabelRegistry, str] | None:
    """Return the family's newest staged or published label registry and its ``ingest.json`` sha256.

    Returns None when the family has no registry.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
    """
    prefix = f"{pool_prefix(family)}{LABELS_DIR}/"
    return _newest_ingest(client, stage_dir, bucket, prefix, LabelRegistry)


def newest_registry(client: Any, stage_dir: Path, bucket: str, family: str) -> LabelRegistry | None:
    """Return the family's newest staged or published label registry, or None when it has none.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
    """
    newest = newest_registry_with_sha(client, stage_dir, bucket, family)
    return None if newest is None else newest[0]


def plan_parts(
    client: Any,
    stage_dir: Path,
    bucket: str,
    family: str,
    kind: Literal["points", "dense"],
    tables: Iterable[tuple[str, Mapping[str, pa.Table], Mapping[str, int]]],
    image_store: ImageStore,
) -> dict[str, PartPlan]:
    """Plan the part of each ``(group, part tables, dropped)``, new parts all created at one time."""
    created_at = datetime.now(UTC)
    return {
        group: plan_group_part(
            client,
            stage_dir,
            bucket=bucket,
            family=family,
            group=group,
            kind=kind,
            part_tables=part_tables,
            image_store=image_store,
            dropped=dropped,
            created_at=created_at,
        )
        for group, part_tables, dropped in tables
    }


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
