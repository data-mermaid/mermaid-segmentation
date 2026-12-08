"""Plan and stage pool parts and label registries once per content, and find the latest published ingests.

Staging loads one ``FamilySnapshot`` of the family's staged and published ingests, plans each part
and the registry against it with pure functions, then writes what the plans say. A part whose
tables, kind and image store match its group's newest part, staged or published, reuses that part;
any other part is staged, even when an older part holds the same tables, so the group's latest part
is always its current content. A registry is planned the same way against the family's newest
registry: its labels, label mapping, seed, taxonomy, parts and dropped counts decide whether it is
reused.
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

from segdata_etl.common.release import list_keys
from segdata_etl.pool.families import family_rules
from segdata_etl.pool.fetch import fetch_pool_objects
from segdata_spec import DATASET_BUCKET
from segdata_spec import stage as spec_stage
from segdata_spec.errors import ObjectExists
from segdata_spec.git import Publishable
from segdata_spec.layout import (
    INGEST_NAME,
    LABELS_DIR,
    cache_path,
    pool_group_prefix,
    pool_labels_prefix,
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
    check_registry_superset,
    content_sha256,
    ingest_id,
    read_registry,
    registry_content_sha256,
)
from segdata_spec.s3 import get_bytes
from segdata_spec.schema import (
    DATASET_TABLES,
    LABELS_SCHEMA,
    LABELS_TABLE,
    MAX_LISTED_IDS,
    conform,
)

_Ingest = TypeVar("_Ingest", IngestPart, LabelRegistry)


def now_utc() -> datetime:
    """Return the current time, the ``created_at`` of the parts and registries a run plans anew."""
    return datetime.now(UTC)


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


def _parsed(data: bytes, model: type[_Ingest]) -> tuple[_Ingest, str]:
    return model.model_validate_json(data), manifest_sha256(data)


@dataclass(frozen=True)
class GroupSnapshot:
    """A group's newest staged or published part and every ingest_id its parts hold.

    Attributes:
        newest: The part with the latest ``created_at`` and the sha256 of its ``ingest.json``.
        taken: The ingest_id of each staged or published part of the group.
    """

    newest: tuple[IngestPart, str]
    taken: frozenset[str]


@dataclass(frozen=True)
class FamilySnapshot:
    """What a family's stage dir and bucket hold, read once before a run plans its ingests.

    Attributes:
        family: The pool family.
        parts: The snapshot of each group with a staged or published part, by group.
        registry: The registry with the latest ``created_at`` and its ``ingest.json`` sha256, or
            None when the family has no registry.
        registry_ids: The ingest_id of each staged or published registry.
        previous_labels: The labels of ``registry``, or None when the family has no registry.
    """

    family: str
    parts: dict[str, GroupSnapshot]
    registry: tuple[LabelRegistry, str] | None
    registry_ids: frozenset[str]
    previous_labels: pa.Table | None

    @property
    def held(self) -> dict[str, str]:
        """The family's groups with a staged or published part, keyed by casefolded name."""
        return {group.casefold(): group for group in self.parts}


def _newest(found: Iterable[tuple[_Ingest, str]]) -> tuple[_Ingest, str] | None:
    return max(found, key=lambda item: item[0].created_at, default=None)


def _group_snapshots(found: Iterable[tuple[IngestPart, str]]) -> dict[str, GroupSnapshot]:
    by_group: dict[str, list[tuple[IngestPart, str]]] = {}
    for part, sha in found:
        by_group.setdefault(part.group, []).append((part, sha))
    snapshots: dict[str, GroupSnapshot] = {}
    for group, parts in by_group.items():
        newest = _newest(parts)
        assert newest is not None, "every listed group holds a part"
        snapshots[group] = GroupSnapshot(
            newest=newest, taken=frozenset(part.ingest_id for part, _ in parts)
        )
    return snapshots


def _registry_labels(
    client: Any, stage_dir: Path, cache_dir: Path, family: str, registry: LabelRegistry, sha: str
) -> pa.Table:
    """Return the labels of ``registry``, read from the stage dir, else fetched into the cache."""
    fetch_pool_objects(
        client, stage_dir, cache_dir, pool_labels_prefix(family, registry.ingest_id), sha
    )
    _, blobs = read_registry(
        (stage_dir, cache_dir), DATASET_BUCKET, family, registry.ingest_id, sha
    )
    return pq.read_table(io.BytesIO(blobs[LABELS_TABLE]))


def family_snapshot(client: Any, stage_dir: Path, cache_dir: Path, family: str) -> FamilySnapshot:
    """Read every staged and published part and registry of ``family``, and the newest labels.

    The stage dir is read first, then the bucket; the newest registry's labels are fetched into
    ``cache_dir`` when only the bucket holds them.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
    """
    root = cache_path(stage_dir, DATASET_BUCKET, pool_prefix(family))
    parts: list[tuple[IngestPart, str]] = []
    registries: list[tuple[LabelRegistry, str]] = []
    for path in sorted(root.glob(f"*/*/{INGEST_NAME}")):
        if path.parent.parent.name == LABELS_DIR:
            registries.append(_parsed(path.read_bytes(), LabelRegistry))
        else:
            parts.append(_parsed(path.read_bytes(), IngestPart))
    published_parts, published_registries = published_ingests(client, DATASET_BUCKET, family)
    registries += published_registries
    registry = _newest(registries)
    return FamilySnapshot(
        family=family,
        parts=_group_snapshots([*parts, *published_parts]),
        registry=registry,
        registry_ids=frozenset(found.ingest_id for found, _ in registries),
        previous_labels=None
        if registry is None
        else _registry_labels(client, stage_dir, cache_dir, family, *registry),
    )


def _refuse_taken(prefix: str, taken: frozenset[str], new_id: str) -> None:
    """Refuse a new ingest whose ``new_id`` an ingest under ``prefix`` already holds.

    Raises:
        ObjectExists: ``new_id`` is in ``taken``.
    """
    if new_id in taken:
        raise ObjectExists(
            f"{prefix}: ingest_id {new_id} is already held by an older ingest with the same "
            "content created the same day; stage this one on another day"
        )


@dataclass(frozen=True)
class PartPlan:
    """A group's part as planned: its content, and whether the newest part is reused.

    ``reused`` holds the newest part's ref when it has the same content, kind and image store,
    else None. ``ingest_id`` is the id the part has either way; ``created_at`` is the reused
    part's time, or the new part's.
    """

    group: str
    kind: Literal["points", "dense"]
    part_tables: Mapping[str, pa.Table]
    image_store: ImageStore
    dropped: Mapping[str, int]
    ingest_id: str
    created_at: datetime
    reused: IngestRef | None


def plan_part(
    snapshot: FamilySnapshot,
    *,
    group: str,
    kind: Literal["points", "dense"],
    part_tables: Mapping[str, pa.Table],
    image_store: ImageStore,
    dropped: Mapping[str, int],
    now: datetime,
) -> PartPlan:
    """Plan a group's part: reuse the group's newest part, or a new part created at ``now``.

    Only the newest part is compared, on its content (tables and ``dropped``), ``kind`` and
    ``image_store``: an older part with the same content does not stop a new part, so the group's
    newest part is always ``part_tables`` under ``image_store``.

    Raises:
        ValueError: The family is not a lowercase key segment, or ``group`` not a group segment.
        SchemaValidationError: A table fails its schema.
        ObjectExists: The new part's ingest_id is already held by an older part of ``group``
            created the same day.
    """
    content = content_sha256(_file_entries(part_tables, DATASET_TABLES), dropped)
    prefix = pool_group_prefix(snapshot.family, group)
    held = snapshot.parts.get(group)
    planned = PartPlan(
        group=group,
        kind=kind,
        part_tables=part_tables,
        image_store=image_store,
        dropped=dropped,
        ingest_id=ingest_id(now, content),
        created_at=now,
        reused=None,
    )
    if held is None:
        return planned
    newest, sha = held.newest
    if (newest.content_sha256, newest.kind, newest.image_store) == (content, kind, image_store):
        return replace(
            planned,
            ingest_id=newest.ingest_id,
            created_at=newest.created_at,
            reused=IngestRef(group=group, ingest_id=newest.ingest_id, sha256=sha),
        )
    _refuse_taken(prefix, held.taken, planned.ingest_id)
    return planned


@dataclass(frozen=True)
class RegistryPlan:
    """A family's label registry as planned: its content, and whether the newest is reused.

    ``ingest_id`` is the id the registry has either way; ``created_at`` is the reused
    registry's time, or the new registry's.
    """

    labels: pa.Table
    label_mapping: LabelMapping | None
    seed: SeedInfo | None
    taxonomy: Pin | None
    parts: Mapping[str, str] | None
    dropped: Mapping[str, int] | None
    ingest_id: str
    created_at: datetime
    reused: bool


def plan_registry(
    snapshot: FamilySnapshot,
    *,
    labels: pa.Table,
    label_mapping: LabelMapping | None,
    seed: SeedInfo | None,
    taxonomy: Pin | None,
    parts: Mapping[str, str] | None,
    dropped: Mapping[str, int] | None,
    now: datetime,
) -> RegistryPlan:
    """Plan the family's registry: reuse the newest registry, or a new one created at ``now``.

    Only the newest registry is compared: an older registry with the same content does not stop
    a new one. The content is ``labels``, ``label_mapping``, ``seed``, ``taxonomy``, ``parts`` and
    ``dropped``; a registry differing in any of them is planned anew.

    Raises:
        ValueError: The family is not a lowercase key segment.
        SchemaValidationError: ``labels`` fails its schema.
        ObjectExists: The new registry's ingest_id is already held by an older registry created
            the same day.
    """
    prefix = f"{pool_prefix(snapshot.family)}{LABELS_DIR}/"
    files = _file_entries({LABELS_TABLE: labels}, {LABELS_TABLE: LABELS_SCHEMA})
    content = registry_content_sha256(files, label_mapping, seed, taxonomy, parts, dropped)
    newest = snapshot.registry
    reused = newest is not None and newest[0].content_sha256 == content
    if newest is not None and reused:
        new_id, created_at = newest[0].ingest_id, newest[0].created_at
    else:
        new_id, created_at = ingest_id(now, content), now
        _refuse_taken(prefix, snapshot.registry_ids, new_id)
    return RegistryPlan(
        labels=labels,
        label_mapping=label_mapping,
        seed=seed,
        taxonomy=taxonomy,
        parts=parts,
        dropped=dropped,
        ingest_id=new_id,
        created_at=created_at,
        reused=reused,
    )


def check_labels(snapshot: FamilySnapshot, labels: pa.Table) -> None:
    """Refuse ``labels`` that do not extend the snapshot's previous labels under the family's rules.

    A family with no registry checks ``labels`` against an empty registry.

    Raises:
        ValueError: The family is not a known pool family.
        SchemaValidationError: ``labels`` do not extend the previous labels.
    """
    rules = family_rules(snapshot.family)
    earlier = (
        LABELS_SCHEMA.empty_table()
        if snapshot.previous_labels is None
        else snapshot.previous_labels
    )
    check_registry_superset(
        earlier, labels, external_ids=rules.external_ids, renamable=rules.renamable
    )


def write_part(
    stage_dir: Path,
    plan: PartPlan,
    *,
    family: str,
    source: SourceInfo,
    etl_package: str,
    etl_command: str,
    repo: Publishable,
) -> IngestRef:
    """Stage the part ``plan`` describes, or return the reused part's ref and write nothing.

    Raises:
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes.
    """
    if plan.reused is not None:
        return plan.reused
    _, ref = spec_stage.stage_part(
        stage_dir,
        bucket=DATASET_BUCKET,
        family=family,
        group=plan.group,
        kind=plan.kind,
        part_tables=plan.part_tables,
        image_store=plan.image_store,
        source=source,
        etl_package=etl_package,
        etl_command=etl_command,
        dropped=plan.dropped,
        created_at=plan.created_at,
        repo=repo,
    )
    assert ref.ingest_id == plan.ingest_id, "the part is staged under its planned ingest_id"
    return ref


def write_registry(
    stage_dir: Path,
    plan: RegistryPlan,
    *,
    family: str,
    source: SourceInfo,
    etl_package: str,
    etl_command: str,
    repo: Publishable,
) -> None:
    """Stage the registry ``plan`` describes; a reused registry writes nothing.

    Raises:
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes.
    """
    if plan.reused:
        return
    registry, _ = spec_stage.stage_registry(
        stage_dir,
        bucket=DATASET_BUCKET,
        family=family,
        labels=plan.labels,
        source=source,
        etl_package=etl_package,
        etl_command=etl_command,
        label_mapping=plan.label_mapping,
        seed=plan.seed,
        taxonomy=plan.taxonomy,
        parts=plan.parts,
        dropped=plan.dropped,
        created_at=plan.created_at,
        repo=repo,
    )
    assert registry.ingest_id == plan.ingest_id, "the registry is staged under its planned id"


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


def refuse_case_variants(held: Mapping[str, str], family: str, groups: Iterable[str]) -> None:
    """Refuse a group of ``groups`` that differs only by case from a group of ``held``.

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


def latest_ingests(client: Any, bucket: str, family: str) -> list[IngestRef]:
    """Return the ref of each group's published part with the latest ``created_at``, by group.

    Label registries are not groups.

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
