"""The staging every pool ingest shares: split tables by image group, then stage labels and parts.

Staging plans against one snapshot of the family's pool, then writes what the plans say. The label
registry is checked to extend the family's newest one and staged before any part, so a run that
stops partway never leaves parts without their labels. Streamed groups are planned and staged one
at a time as they come, so an ingest can stage each group as soon as it is built. Each group's
part is staged, or the group's newest part with the same content is reused; a part still in the
stage dir gets the copy and upload plans of its own image and mask keys written, so a rerun
restores a lost plan.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc

from segdata_etl.common.copy_plan import StagedFile, write_copies, write_plan_uploads
from segdata_etl.common.stage import ETL_PACKAGE
from segdata_etl.pool.stage import (
    FamilySnapshot,
    PartPlan,
    RegistryPlan,
    check_labels,
    now_utc,
    plan_part,
    plan_registry,
    refuse_case_variants,
    write_part,
    write_registry,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import SchemaValidationError
from segdata_spec.git import Publishable
from segdata_spec.layout import cache_path, pool_part_prefix
from segdata_spec.manifest import ImageStore, IngestRef, LabelMapping, Pin, SourceInfo
from segdata_spec.schema import (
    IMAGES_TABLE,
    LABEL_COUNTS_TABLE,
    MAX_LISTED_IDS,
    POINTS_TABLE,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GroupTables:
    """One group's part tables, its dropped counts and the plans its keys may need.

    Attributes:
        group: The image group.
        tables: The part's tables, keyed by file name; empty images when every image was dropped.
        dropped: The group's dropped counts by reason.
        copies: Copy plan entries; a staged part keeps those whose destination is one of its keys.
        uploads: Staged files; a staged part plans those whose key is one of its keys.
        source: The part's source, when it differs from the ingest's.
    """

    group: str
    tables: Mapping[str, pa.Table]
    dropped: Mapping[str, int]
    copies: Sequence[Mapping[str, Any]] = ()
    uploads: Sequence[StagedFile] = ()
    source: SourceInfo | None = None


@dataclass(frozen=True)
class StagedIngest:
    """What ``stage_ingest`` staged.

    Attributes:
        refs: The ref of each group's staged or reused part, in the order the groups came.
        emptied: Each group whose images were all dropped, with its dropped counts by reason.
    """

    refs: list[IngestRef]
    emptied: dict[str, dict[str, int]]


def _partition(table: pa.Table, keys: pa.ChunkedArray) -> dict[str, pa.Table]:
    """Split ``table`` into one table per value of ``keys``, keeping row order within each."""
    order = pc.sort_indices(keys)
    ordered = table.take(order)
    counts = {row["values"]: row["counts"] for row in pc.value_counts(keys).to_pylist()}
    parts: dict[str, pa.Table] = {}
    offset = 0
    for key in sorted(counts):
        parts[key] = ordered.slice(offset, counts[key])
        offset += counts[key]
    return parts


def _partition_by_image_group(table: pa.Table, images: pa.Table, what: str) -> dict[str, pa.Table]:
    """Split the rows of ``table`` by the group of the image each names, keeping row order.

    Raises:
        SchemaValidationError: A row names an image_id that is not in ``images``.
    """
    position = pc.index_in(table.column("image_id"), value_set=images.column("image_id"))
    if position.null_count:
        orphans = table.column("image_id").filter(pc.is_null(position)).unique().to_pylist()
        raise SchemaValidationError(
            f"{what} name image_ids {sorted(orphans)[:MAX_LISTED_IDS]} that are not in "
            f"{IMAGES_TABLE}"
        )
    return _partition(table, images.column("group").take(position))


def _refuse_case_collisions(groups: Iterable[str]) -> None:
    """Refuse a repeated group, and groups that differ only by case (colliding folders on disk).

    Raises:
        ValueError: A group repeats or two groups are equal ignoring case; every such group is named.
    """
    by_folded: dict[str, list[str]] = {}
    for group in groups:
        by_folded.setdefault(group.casefold(), []).append(group)
    colliding = sorted(g for same in by_folded.values() if len(same) > 1 for g in same)
    if colliding:
        raise ValueError(f"groups {colliding} repeat or differ only by case")


def split_by_group(
    images: pa.Table,
    points: pa.Table | None = None,
    label_counts: pa.Table | None = None,
    *,
    dropped_by_group: Mapping[str, Mapping[str, int]],
    copies: Sequence[Mapping[str, Any]] = (),
    uploads: Sequence[StagedFile] = (),
) -> list[GroupTables]:
    """Split whole ingest tables into one ``GroupTables`` per group, in group order.

    Each group's tables are the tables given, keyed by file name; a group with no row of a given
    table gets it empty, and a group of ``dropped_by_group`` with no image gets every table empty.
    Row order within each group is kept. Every group carries all of ``copies`` and ``uploads``;
    ``stage_ingest`` plans only a part's own keys.

    Raises:
        SchemaValidationError: A point or label count names an image_id that is not in ``images``.
        ValueError: Two groups differ only by case.
    """
    image_groups = images.column("group").unique().to_pylist()
    _refuse_case_collisions({*image_groups, *dropped_by_group})
    owned = {
        name: (table, _partition_by_image_group(table, images, what))
        for name, table, what in (
            (POINTS_TABLE, points, "points"),
            (LABEL_COUNTS_TABLE, label_counts, "label_counts"),
        )
        if table is not None
    }
    by_group = _partition(images, images.column("group"))
    return [
        GroupTables(
            group=group,
            tables={
                IMAGES_TABLE: by_group.get(group, images.slice(0, 0)),
                **{
                    name: split.get(group, table.slice(0, 0))
                    for name, (table, split) in owned.items()
                },
            },
            dropped=dropped_by_group.get(group, {}),
            copies=copies,
            uploads=uploads,
        )
        for group in sorted({*by_group, *dropped_by_group})
    ]


def _is_emptied(group: GroupTables, kind: Literal["points", "dense"]) -> bool:
    """Whether the group stages no part: it has no image, or is a points group with no point."""
    if group.tables[IMAGES_TABLE].num_rows == 0:
        return True
    return kind == "points" and group.tables[POINTS_TABLE].num_rows == 0


def _part_keys(images: pa.Table, image_store: ImageStore) -> frozenset[str]:
    """Return the dataset-bucket keys of a part's images and masks under ``image_store``."""
    masks = [key for key in images.column("mask_key").to_pylist() if key is not None]
    return frozenset(
        image_store.prefix + key for key in [*images.column("key").to_pylist(), *masks]
    )


def _write_part_plans(
    stage_dir: Path,
    part_prefix: str,
    copies: Sequence[Mapping[str, Any]],
    uploads: Sequence[StagedFile],
) -> None:
    """Write the part's ``copies.jsonl`` and ``uploads.jsonl``, each when non-empty."""
    if copies:
        write_copies(stage_dir, part_prefix, copies)
    if uploads:
        write_plan_uploads(stage_dir, part_prefix, uploads)


def _write_group(
    stage_dir: Path,
    group: GroupTables,
    part: PartPlan,
    *,
    family: str,
    source: SourceInfo,
    command: str,
    repo: Publishable,
) -> tuple[IngestRef, frozenset[str]]:
    """Stage the group's planned part and, when it is in the stage dir, its copy and upload plans.

    ``group`` carries only its own part's copies and uploads.

    Returns:
        The part's ref, and the keys its plans cover: none for a part reused from the bucket.
    """
    ref = write_part(
        stage_dir,
        part,
        family=family,
        source=source if group.source is None else group.source,
        etl_package=ETL_PACKAGE,
        etl_command=command,
        repo=repo,
    )
    logger.info(
        "group %s: part %s %s",
        group.group,
        ref.ingest_id,
        "staged" if part.reused is None else "unchanged",
    )
    part_prefix = pool_part_prefix(family, group.group, ref.ingest_id)
    if not cache_path(stage_dir, DATASET_BUCKET, part_prefix).is_dir():
        return ref, frozenset()
    keys = _part_keys(group.tables[IMAGES_TABLE], part.image_store)
    _write_part_plans(stage_dir, part_prefix, group.copies, group.uploads)
    return ref, keys


def _delete_unplanned(stage_dir: Path, uploads: Iterable[str], planned: frozenset[str]) -> None:
    """Delete each staged upload file of ``uploads`` that no staged part plans."""
    for key in uploads:
        if key not in planned:
            cache_path(stage_dir, DATASET_BUCKET, key).unlink()


@dataclass(frozen=True)
class IngestPlan:
    """An ingest as planned against one family snapshot, before anything is staged.

    Attributes:
        family: The family of the snapshot the ingest was planned against; it is staged under this.
        registry: The family's label registry.
        parts: Each kept group, with only its own copies and uploads, and its part, in group order.
        uploads: The key of every staged upload file of the groups, kept or emptied.
        emptied: Each group whose images were all dropped, with its dropped counts by reason.
    """

    family: str
    registry: RegistryPlan
    parts: list[tuple[GroupTables, PartPlan]]
    uploads: frozenset[str]
    emptied: dict[str, dict[str, int]]


def _own_plans(group: GroupTables, image_store: ImageStore) -> GroupTables:
    """Return ``group`` keeping only the copies and uploads of its part's keys."""
    keys = _part_keys(group.tables[IMAGES_TABLE], image_store)
    return replace(
        group,
        copies=[entry for entry in group.copies if entry["dst_key"] in keys],
        uploads=[file for file in group.uploads if file.key in keys],
    )


def plan_ingest(
    snapshot: FamilySnapshot,
    *,
    kind: Literal["points", "dense"],
    groups: Sequence[GroupTables],
    labels: pa.Table,
    label_mapping: LabelMapping | None,
    taxonomy: Pin | None,
    image_store: ImageStore,
    release_dropped: Mapping[str, int] | None,
    now: datetime,
) -> IngestPlan:
    """Plan the registry and a part per kept group of ``groups``, every new one created at ``now``.

    ``labels`` must extend the snapshot's previous labels, and no group may repeat or differ only
    by case from another group or a held group. A group with no image, or a points group with no
    point, plans no part and is reported in ``IngestPlan.emptied``. With ``release_dropped``, the
    registry records each part's ingest_id and the release drops.

    Raises:
        SchemaValidationError: ``labels`` do not extend the previous labels, or a table fails its
            schema.
        ValueError: The family is not a known pool family, a group not a group segment, or a
            group repeats or differs only by case from another group or a held group.
        ObjectExists: A new part's or the registry's ingest_id is already held by an older
            ingest created the same day.
    """
    check_labels(snapshot, labels)
    _refuse_case_collisions(group.group for group in groups)
    refuse_case_variants(snapshot.held, snapshot.family, (group.group for group in groups))
    kept = [group for group in groups if not _is_emptied(group, kind)]
    parts = [
        (
            _own_plans(group, image_store),
            plan_part(
                snapshot,
                group=group.group,
                kind=kind,
                part_tables=group.tables,
                image_store=image_store,
                dropped=group.dropped,
                now=now,
            ),
        )
        for group in kept
    ]
    registry = plan_registry(
        snapshot,
        labels=labels,
        label_mapping=label_mapping,
        seed=None,
        taxonomy=taxonomy,
        parts={part.group: part.ingest_id for _, part in parts} if release_dropped else None,
        dropped=dict(release_dropped) if release_dropped else None,
        now=now,
    )
    return IngestPlan(
        family=snapshot.family,
        registry=registry,
        parts=parts,
        uploads=frozenset(file.key for group in groups for file in group.uploads),
        emptied={
            group.group: dict(group.dropped)
            for group in sorted(groups, key=lambda group: group.group)
            if _is_emptied(group, kind)
        },
    )


def write_ingest(
    stage_dir: Path,
    plan: IngestPlan,
    *,
    source: SourceInfo,
    command: str,
    repo: Publishable,
) -> StagedIngest:
    """Stage the planned registry, then each planned part and its plans; delete unplanned uploads.

    Everything is staged under ``plan.family``.

    Raises:
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes.
    """
    write_registry(
        stage_dir,
        plan.registry,
        family=plan.family,
        source=source,
        etl_package=ETL_PACKAGE,
        etl_command=command,
        repo=repo,
    )
    refs: list[IngestRef] = []
    planned: frozenset[str] = frozenset()
    for group, part in plan.parts:
        ref, keys = _write_group(
            stage_dir,
            group,
            part,
            family=plan.family,
            source=source,
            command=command,
            repo=repo,
        )
        refs.append(ref)
        planned |= keys
    _delete_unplanned(stage_dir, plan.uploads, planned)
    return StagedIngest(refs=refs, emptied=plan.emptied)


def _stage_streamed(
    stage_dir: Path,
    snapshot: FamilySnapshot,
    groups: Iterable[GroupTables],
    *,
    kind: Literal["points", "dense"],
    image_store: ImageStore,
    source: SourceInfo,
    command: str,
    repo: Publishable,
) -> StagedIngest:
    """Plan and stage each group's part as it comes, each new part created when it is planned.

    A group that repeats, or differs only by case from an earlier group or a held group, is
    refused, the groups before it being staged. Every staged file of the groups' uploads that no
    staged part plans is deleted afterwards.
    """
    refs: list[IngestRef] = []
    emptied: dict[str, dict[str, int]] = {}
    seen: dict[str, str] = {}
    planned: frozenset[str] = frozenset()
    uploads: set[str] = set()
    for group in groups:
        earlier = seen.get(group.group.casefold())
        if earlier is not None:
            raise ValueError(
                f"groups {sorted([earlier, group.group])} repeat or differ only by case"
            )
        seen[group.group.casefold()] = group.group
        refuse_case_variants(snapshot.held, snapshot.family, [group.group])
        uploads.update(file.key for file in group.uploads)
        if _is_emptied(group, kind):
            emptied[group.group] = dict(group.dropped)
            continue
        part = plan_part(
            snapshot,
            group=group.group,
            kind=kind,
            part_tables=group.tables,
            image_store=image_store,
            dropped=group.dropped,
            now=now_utc(),
        )
        ref, keys = _write_group(
            stage_dir,
            _own_plans(group, image_store),
            part,
            family=snapshot.family,
            source=source,
            command=command,
            repo=repo,
        )
        refs.append(ref)
        planned |= keys
    _delete_unplanned(stage_dir, uploads, planned)
    return StagedIngest(refs=refs, emptied=dict(sorted(emptied.items())))


def stage_ingest(
    snapshot: FamilySnapshot,
    stage_dir: Path,
    *,
    kind: Literal["points", "dense"],
    groups: Iterable[GroupTables],
    labels: pa.Table,
    label_mapping: LabelMapping | None,
    taxonomy: Pin | None,
    image_store: ImageStore,
    source: SourceInfo,
    command: str,
    repo: Publishable,
) -> StagedIngest:
    """Stage the family's label registry, then one part per group of ``groups``.

    ``snapshot`` is the family's pool as the caller loaded it; its family names the registry and
    every part. ``labels`` must extend its previous labels under the family's rules. The registry is staged first and ``groups`` is
    consumed one group at a time, each planned and staged before the next is taken.

    A group with no image, or a points group with no point, stages no part and is reported in
    ``StagedIngest.emptied``; the caller logs it and decides the exit status. A part still in the
    stage dir, new or reused, gets the copies and uploads of its group whose destination keys are
    its image and mask keys under ``image_store``'s prefix. A part reused from the bucket gets
    none, and every staged file of the groups' uploads that no staged part plans is deleted from
    the stage dir.

    Raises:
        SchemaValidationError: ``labels`` do not extend the newest registry, nothing being
            staged; or a table fails its schema.
        ValueError: The snapshot's family is not a known pool family or a group not a group
            segment; or a group differs only by case from another group of ``groups`` or from a
            staged or published group of the family, the groups before it being staged.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes, or a new part's
            ingest_id is already held by an older part of its group created the same day.
    """
    check_labels(snapshot, labels)
    registry = plan_registry(
        snapshot,
        labels=labels,
        label_mapping=label_mapping,
        seed=None,
        taxonomy=taxonomy,
        parts=None,
        dropped=None,
        now=now_utc(),
    )
    write_registry(
        stage_dir,
        registry,
        family=snapshot.family,
        source=source,
        etl_package=ETL_PACKAGE,
        etl_command=command,
        repo=repo,
    )
    return _stage_streamed(
        stage_dir,
        snapshot,
        groups,
        kind=kind,
        image_store=image_store,
        source=source,
        command=command,
        repo=repo,
    )
