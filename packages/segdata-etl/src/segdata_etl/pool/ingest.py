"""The staging every pool ingest shares: split tables by image group, then stage labels and parts.

The label registry is checked to extend the family's newest one and staged before any part, so a
run that stops partway never leaves parts without their labels. The groups are staged one at a
time as they come, so an ingest can stage each group as soon as it is built. Each group's part is
staged, or the group's newest part with the same content is reused; a part still in the stage dir
gets the copy and upload plans of its own image and mask keys written, so a rerun restores a lost
plan.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc

from segdata_etl.common.copy_plan import StagedFile, write_copies, write_plan_uploads
from segdata_etl.common.stage import ETL_PACKAGE
from segdata_etl.pool.families import family_rules
from segdata_etl.pool.index import previous_labels
from segdata_etl.pool.stage import PartPlan, plan_group_part, stage_group_part, stage_registry
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import SchemaValidationError
from segdata_spec.git import Publishable
from segdata_spec.layout import cache_path, pool_part_prefix
from segdata_spec.manifest import ImageStore, IngestRef, LabelMapping, Pin, SourceInfo
from segdata_spec.pool import check_registry_superset
from segdata_spec.schema import (
    IMAGES_TABLE,
    LABEL_COUNTS_TABLE,
    LABELS_SCHEMA,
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


def _part_keys(images: pa.Table, prefix: str) -> frozenset[str]:
    """Return the destination keys of the images and masks of ``images`` under ``prefix``."""
    keys = images.column("key").to_pylist()
    masks = [key for key in images.column("mask_key").to_pylist() if key is not None]
    return frozenset(prefix + key for key in [*keys, *masks])


def _write_part_plans(
    stage_dir: Path,
    part_prefix: str,
    keys: frozenset[str],
    copies: Sequence[Mapping[str, Any]],
    uploads: Sequence[StagedFile],
) -> None:
    """Write the part's ``copies.jsonl`` and ``uploads.jsonl`` of ``keys``, each when non-empty."""
    own_copies = [entry for entry in copies if entry["dst_key"] in keys]
    own_uploads = [file for file in uploads if file.key in keys]
    if own_copies:
        write_copies(stage_dir, part_prefix, own_copies)
    if own_uploads:
        write_plan_uploads(stage_dir, part_prefix, own_uploads)


def _plan_parts(
    client: Any,
    stage_dir: Path,
    family: str,
    groups: Sequence[GroupTables],
    kind: Literal["points", "dense"],
) -> dict[str, PartPlan]:
    """Plan the part of every group that stages one, new parts all created at one time."""
    created_at = datetime.now(UTC)
    return {
        group.group: plan_group_part(
            client,
            stage_dir,
            bucket=DATASET_BUCKET,
            family=family,
            group=group.group,
            part_tables=group.tables,
            created_at=created_at,
        )
        for group in groups
        if not _is_emptied(group, kind)
    }


def _refuse_seen_case(seen: dict[str, str], group: str) -> None:
    """Refuse ``group`` when an earlier group equals it ignoring case, or exactly; record it otherwise.

    Raises:
        ValueError: An earlier group repeats ``group`` or differs from it only by case; both are named.
    """
    earlier = seen.get(group.casefold())
    if earlier is not None:
        raise ValueError(f"groups {sorted([earlier, group])} repeat or differ only by case")
    seen[group.casefold()] = group


def _stage_groups(
    client: Any,
    stage_dir: Path,
    groups: Iterable[GroupTables],
    *,
    family: str,
    kind: Literal["points", "dense"],
    image_store: ImageStore,
    source: SourceInfo,
    plans: Mapping[str, PartPlan],
    command: str,
    repo: Publishable,
) -> StagedIngest:
    """Stage each group's part as it comes, at its planned time when ``plans`` holds it.

    Every staged file of the groups' uploads that no staged part plans is deleted afterwards.
    """
    refs: list[IngestRef] = []
    emptied: dict[str, dict[str, int]] = {}
    seen: dict[str, str] = {}
    planned: set[str] = set()
    uploads: dict[str, StagedFile] = {}
    for group in groups:
        _refuse_seen_case(seen, group.group)
        uploads.update((file.key, file) for file in group.uploads)
        if _is_emptied(group, kind):
            emptied[group.group] = dict(group.dropped)
            continue
        plan = plans.get(group.group)
        ref, created = stage_group_part(
            client,
            stage_dir,
            bucket=DATASET_BUCKET,
            family=family,
            group=group.group,
            kind=kind,
            part_tables=group.tables,
            image_store=image_store,
            source=source if group.source is None else group.source,
            etl_package=ETL_PACKAGE,
            etl_command=command,
            dropped=group.dropped,
            created_at=None if plan is None else plan.created_at,
            repo=repo,
        )
        logger.info(
            "group %s: part %s %s", group.group, ref.ingest_id, "staged" if created else "unchanged"
        )
        part_prefix = pool_part_prefix(family, group.group, ref.ingest_id)
        if cache_path(stage_dir, DATASET_BUCKET, part_prefix).is_dir():
            keys = _part_keys(group.tables[IMAGES_TABLE], image_store.prefix)
            _write_part_plans(stage_dir, part_prefix, keys, group.copies, group.uploads)
            planned |= keys
        refs.append(ref)
    for key in uploads:
        if key not in planned:
            cache_path(stage_dir, DATASET_BUCKET, key).unlink(missing_ok=True)
    return StagedIngest(refs=refs, emptied=dict(sorted(emptied.items())))


def stage_ingest(
    client: Any,
    stage_dir: Path,
    cache_dir: Path,
    *,
    family: str,
    kind: Literal["points", "dense"],
    groups: Iterable[GroupTables],
    labels: pa.Table,
    label_mapping: LabelMapping | None,
    taxonomy: Pin | None,
    image_store: ImageStore,
    source: SourceInfo,
    release_dropped: Mapping[str, int] | None = None,
    command: str,
    repo: Publishable,
) -> StagedIngest:
    """Stage the family's label registry, then one part per group of ``groups``.

    ``labels`` must extend the family's newest staged or published registry, read through
    ``cache_dir``, under the family's rules. With no ``release_dropped``, the registry is staged
    first and ``groups`` is consumed one group at a time, each staged before the next is taken.
    With ``release_dropped``, every group is taken first and its part planned, and the registry
    records each group's part ingest_id and the release drops before the parts are staged.

    A group with no image, or a points group with no point, stages no part and is reported in
    ``StagedIngest.emptied``; the caller logs it and decides the exit status. A part still in the
    stage dir, new or reused, gets the copies and uploads of its group whose destination keys are
    its image and mask keys under ``image_store``'s prefix. A part reused from the bucket gets
    none, and every staged file of the groups' uploads that no staged part plans is deleted from
    the stage dir.

    Raises:
        SchemaValidationError: ``labels`` do not extend the newest registry, nothing being
            staged; or a table fails its schema.
        ValueError: ``family`` is not a known pool family or a group not a group segment; or two
            groups differ only by case, the groups before the second being staged.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes, or a new part's
            ingest_id is already held by an older part of its group created the same day.
    """
    rules = family_rules(family)
    prev = previous_labels(client, stage_dir, cache_dir, family)
    earlier = LABELS_SCHEMA.empty_table() if prev is None else prev
    check_registry_superset(
        earlier, labels, external_ids=rules.external_ids, renamable=rules.renamable
    )
    plans: dict[str, PartPlan] = {}
    if release_dropped:
        groups = list(groups)
        _refuse_case_collisions(group.group for group in groups)
        plans = _plan_parts(client, stage_dir, family, groups, kind)
    stage_registry(
        client,
        stage_dir,
        bucket=DATASET_BUCKET,
        family=family,
        labels=labels,
        source=source,
        etl_package=ETL_PACKAGE,
        etl_command=command,
        label_mapping=label_mapping,
        taxonomy=taxonomy,
        parts={group: plan.ingest_id for group, plan in plans.items()} if release_dropped else None,
        dropped=dict(release_dropped) if release_dropped else None,
        repo=repo,
    )
    return _stage_groups(
        client,
        stage_dir,
        groups,
        family=family,
        kind=kind,
        image_store=image_store,
        source=source,
        plans=plans,
        command=command,
        repo=repo,
    )
