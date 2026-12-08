"""Pure nodes of the pool seed: every decision, and no read or write."""

from __future__ import annotations

import io
from collections.abc import Mapping
from datetime import datetime

import pyarrow as pa
import pyarrow.parquet as pq

from segdata_etl.catalog_datasets import PinnedVersion, SeedPlan
from segdata_etl.pool import stage as pool_stage
from segdata_etl.pool.families import family_rules
from segdata_etl.pool.ingest import split_by_group
from segdata_etl.pool.seed import SEED_SOURCE_TYPE
from segdata_etl.pool.selection import SelectionConfig, SelectionSource
from segdata_etl.pool.stage import FamilySnapshot
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.git import Publishable
from segdata_spec.layout import (
    check_group_segment,
    check_segment,
    dataset_prefix,
    image_store_segment,
)
from segdata_spec.manifest import Manifest, Pin, SourceInfo
from segdata_spec.pool import IngestPart, SeedInfo
from segdata_spec.schema import (
    IMAGES_TABLE,
    LABEL_COUNTS_TABLE,
    LABELS_TABLE,
    MAX_LISTED_IDS,
    POINTS_TABLE,
)

# A seed's parts, by group: each part's tables by file name.
Parts = dict[str, Mapping[str, pa.Table]]


def _read_parquet(data: bytes) -> pa.Table:
    return pq.read_table(io.BytesIO(data))


def _family(manifest: Manifest, family: str | None) -> str:
    """Return ``family``, else the segment of the manifest's ``images/<family>/`` image store.

    Raises:
        ValueError: ``family`` is None and the image store is not ``images/<segment>/``, or the
            family is not a lowercase key segment or has no family rules.
    """
    if family is None:
        try:
            family = image_store_segment(manifest.image_store.prefix)
        except ValueError as exc:
            raise ValueError(f"{exc}; pass --params family=<family>") from exc
    check_segment(family, "family")
    family_rules(family)
    return family


def _split(manifest: Manifest, tables: Mapping[str, bytes]) -> Parts:
    """Split the version's images and its points, or a dense version's label counts, by group.

    Raises:
        SchemaValidationError: A point or label count names an image outside the version.
        ValueError: Two groups differ only by case, or a group is not a group key segment.
    """
    images = _read_parquet(tables[IMAGES_TABLE])
    if manifest.kind == "dense":
        split = split_by_group(
            images, label_counts=_read_parquet(tables[LABEL_COUNTS_TABLE]), dropped_by_group={}
        )
    else:
        split = split_by_group(images, _read_parquet(tables[POINTS_TABLE]), dropped_by_group={})
    parts: Parts = {group.group: group.tables for group in split}
    invalid = set()
    for group in parts:
        try:
            check_group_segment(group)
        except ValueError:
            invalid.add(group)
    if invalid:
        raise ValueError(f"groups {sorted(invalid)} are not group key segments")
    return parts


def check_inputs(
    repo: Publishable, version: PinnedVersion, family: str | None
) -> tuple[Publishable, str, Pin, Manifest, Parts, pa.Table]:
    """Pass ``repo`` through, with the version's family, pin, manifest, parts and labels.

    Kedro loads the inputs in order, so an unpublishable tree is refused before the version is
    read. The family is the ``family`` param, else the version's image store segment. Every later
    node takes these outputs.

    Raises:
        ValueError: The family cannot be derived, is not a lowercase key segment or has no family
            rules; or two groups differ only by case, or a group is not a group key segment.
        SchemaValidationError: A point or label count names an image outside the version.
    """
    manifest = version.manifest
    resolved = _family(manifest, family)
    parts = _split(manifest, version.tables)
    labels = _read_parquet(version.tables[LABELS_TABLE])
    return repo, resolved, version.pin, manifest, parts, labels


def refuse_older_reseed(snapshot: FamilySnapshot, pin: Pin) -> FamilySnapshot:
    """Refuse a version dated before the one the family's newest registry was seeded from.

    Returns ``snapshot``, so the seed is planned only after this check.

    Raises:
        PublishRefused: The newest registry's seed pins ``pin.name`` at a later date than
            ``pin.version``; an equal date is not later.
    """
    newest = snapshot.registry
    seeded = None if newest is None or newest[0].seed is None else newest[0].seed.pin
    if seeded is not None and seeded.name == pin.name and seeded.version[:8] > pin.version[:8]:
        raise PublishRefused(
            f"pool {snapshot.family}: {pin.name} {pin.version} is older than {seeded.version}, "
            "which the newest label registry was seeded from; seed oldest first"
        )
    return snapshot


def check_labels(snapshot: FamilySnapshot, labels: pa.Table) -> pa.Table:
    """Return ``labels``, refused when they do not extend the family's previous labels.

    A family with no previous labels takes any labels.

    Raises:
        SchemaValidationError: ``labels`` do not extend the previous labels.
    """
    if snapshot.previous_labels is not None:
        pool_stage.check_labels(snapshot, labels)
    return labels


def refuse_ingested(snapshot: FamilySnapshot, parts: list[IngestPart]) -> FamilySnapshot:
    """Refuse to seed a family that holds a staged or published part an ingest made.

    Returns ``snapshot``, so the seed is planned only after this check.

    Raises:
        PublishRefused: A part of ``parts`` has a source that is not a seed.
    """
    ingested = sorted(
        f"{part.group}/{part.ingest_id}" for part in parts if part.source.type != SEED_SOURCE_TYPE
    )
    if ingested:
        raise PublishRefused(
            f"pool {snapshot.family} already holds ingest parts {ingested[:MAX_LISTED_IDS]}; "
            "a seed would hide them"
        )
    return snapshot


def refuse_case_variants(snapshot: FamilySnapshot, parts: Parts) -> Parts:
    """Return ``parts``, refused when a group differs only by case from a group of the family.

    Raises:
        ValueError: A group equals a staged or published group ignoring case, but not exactly.
    """
    pool_stage.refuse_case_variants(snapshot.held, snapshot.family, parts)
    return parts


def _selection_config(
    manifest: Manifest, family: str, pinned: dict[str, str], labels_ingest: str
) -> SelectionConfig:
    """Return the pinned selection that resolves ``pinned`` and ``labels_ingest`` as ``manifest``."""
    return SelectionConfig(
        dataset=manifest.dataset,
        family=family,
        kind=manifest.kind,
        policy="pinned",
        pinned=pinned,
        labels_ingest=labels_ingest,
        taxonomy=manifest.taxonomy,
        label_mode="identity",
        source=SelectionSource(
            type=manifest.source.type,
            citation=manifest.source.citation,
            license=manifest.source.license,
        ),
    )


def plan_seed(
    *,
    snapshot: FamilySnapshot,
    manifest: Manifest,
    parts: Parts,
    labels: pa.Table,
    pin: Pin,
    clock: datetime,
    run_command: str,
    repo: Publishable,
) -> SeedPlan:
    """Plan every group's part and the registry at ``clock``, and the selection that pins them.

    The parts are planned first, so the registry records the ids the parts get.

    Raises:
        SchemaValidationError: A table fails its schema.
        ObjectExists: A new part's or the registry's ingest_id is already held by an older one
            created the same day.
    """
    planned = [
        pool_stage.plan_part(
            snapshot,
            group=group,
            kind=manifest.kind,
            part_tables=tables,
            image_store=manifest.image_store,
            dropped={},
            now=clock,
        )
        for group, tables in sorted(parts.items())
    ]
    pinned = {part.group: part.ingest_id for part in planned}
    registry = pool_stage.plan_registry(
        snapshot,
        labels=labels,
        label_mapping=manifest.label_mapping,
        seed=SeedInfo(pin=pin, dropped=manifest.stats.dropped),
        taxonomy=manifest.taxonomy,
        parts=pinned,
        dropped=None,
        now=clock,
    )
    return SeedPlan(
        registry=registry,
        parts=planned,
        source=SourceInfo(
            type=SEED_SOURCE_TYPE,
            uri=f"s3://{DATASET_BUCKET}/{dataset_prefix(pin.name, pin.version)}",
            revision=pin.manifest_sha256,
        ),
        command=run_command,
        repo=repo,
        selection=_selection_config(manifest, snapshot.family, pinned, registry.ingest_id),
    )
