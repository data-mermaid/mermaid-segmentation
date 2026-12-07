"""The staging every pool ingest shares: split tables by image group, then stage labels and parts.

The label registry is checked to extend the family's newest one and staged before any part, so a
run that stops partway never leaves parts without their labels. Each group's part is staged, or
the group's newest part with the same content is reused; a part still in the stage dir gets the
copy and upload plans of its own image and mask keys written, so a rerun restores a lost plan.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc

from segdata_etl.common.copy_plan import StagedFile, write_copies, write_plan_uploads
from segdata_etl.common.stage import ETL_PACKAGE
from segdata_etl.pool.index import previous_labels
from segdata_etl.pool.stage import stage_group_part, stage_registry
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


@dataclass(frozen=True)
class StagedIngest:
    """What ``stage_ingest`` staged.

    Attributes:
        refs: The ref of each group's staged or reused part, in group order.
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


def _refuse_case_collisions(groups: Sequence[str]) -> None:
    """Refuse groups that differ only by case; their folders collide on a case-insensitive disk.

    Raises:
        ValueError: Two or more groups are equal ignoring case; every such group is named.
    """
    by_folded: dict[str, list[str]] = {}
    for group in groups:
        by_folded.setdefault(group.casefold(), []).append(group)
    colliding = sorted(g for same in by_folded.values() if len(same) > 1 for g in same)
    if colliding:
        raise ValueError(f"groups {colliding} differ only by case")


def split_by_group(
    images: pa.Table, points: pa.Table | None = None, label_counts: pa.Table | None = None
) -> dict[str, dict[str, pa.Table]]:
    """Split images, and points and label counts when given, into one table set per image group.

    Each group's set holds the tables given, keyed by file name; a group with no row of a given
    table gets it empty. Row order within each group is kept.

    Raises:
        SchemaValidationError: A point or label count names an image_id that is not in ``images``.
        ValueError: Two groups differ only by case.
    """
    _refuse_case_collisions(images.column("group").unique().to_pylist())
    owned = {
        name: (table, _partition_by_image_group(table, images, what))
        for name, table, what in (
            (POINTS_TABLE, points, "points"),
            (LABEL_COUNTS_TABLE, label_counts, "label_counts"),
        )
        if table is not None
    }
    return {
        group: {
            IMAGES_TABLE: part,
            **{
                name: by_group.get(group, table.slice(0, 0))
                for name, (table, by_group) in owned.items()
            },
        }
        for group, part in _partition(images, images.column("group")).items()
    }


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


def stage_ingest(
    client: Any,
    stage_dir: Path,
    cache_dir: Path,
    *,
    family: str,
    kind: Literal["points", "dense"],
    images: pa.Table,
    points: pa.Table | None,
    label_counts: pa.Table | None,
    labels: pa.Table,
    label_mapping: LabelMapping | None,
    taxonomy: Pin | None,
    renamable: Sequence[str] = ("name",),
    external_ids: bool,
    image_store: ImageStore,
    source: SourceInfo,
    dropped_by_group: Mapping[str, Mapping[str, int]],
    copies: Sequence[Mapping[str, Any]] = (),
    uploads: Sequence[StagedFile] = (),
    command: str,
    repo: Publishable,
) -> StagedIngest:
    """Stage the family's label registry, then one part per image group.

    A group of ``dropped_by_group`` with no image in ``images``, or a points group with no point
    left, stages no part and is reported in ``StagedIngest.emptied``; the caller logs it and
    decides the exit status. ``labels`` must extend the family's newest staged or published
    registry, read through ``cache_dir``.

    A part still in the stage dir, new or reused, gets the ``copies`` and ``uploads`` whose
    destination keys are its image and mask keys under ``image_store``'s prefix. A part reused
    from the bucket gets none, and every staged file of ``uploads`` that no staged part plans is
    deleted from the stage dir.

    Raises:
        SchemaValidationError: ``labels`` do not extend the newest registry, nothing being
            staged; a point or label count names an image outside ``images``; or a table fails
            its schema.
        ValueError: ``family`` is not a lowercase key segment or a group not a group segment;
            or two groups differ only by case, nothing being staged.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes, or a new part's
            ingest_id is already held by an older part of its group created the same day.
    """
    parts = split_by_group(images, points, label_counts)
    prev = previous_labels(client, stage_dir, cache_dir, family)
    earlier = LABELS_SCHEMA.empty_table() if prev is None else prev
    check_registry_superset(earlier, labels, external_ids=external_ids, renamable=renamable)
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
        repo=repo,
    )
    if kind == "points":
        parts = {group: tables for group, tables in parts.items() if tables[POINTS_TABLE].num_rows}
    emptied = {
        group: dict(dropped_by_group.get(group, {}))
        for group in {*dropped_by_group, *images.column("group").to_pylist()}
        if group not in parts
    }
    refs = []
    planned: set[str] = set()
    for group, tables in sorted(parts.items()):
        ref, _ = stage_group_part(
            client,
            stage_dir,
            bucket=DATASET_BUCKET,
            family=family,
            group=group,
            kind=kind,
            part_tables=tables,
            image_store=image_store,
            source=source,
            etl_package=ETL_PACKAGE,
            etl_command=command,
            dropped=dropped_by_group.get(group, {}),
            repo=repo,
        )
        part_prefix = pool_part_prefix(family, group, ref.ingest_id)
        if cache_path(stage_dir, DATASET_BUCKET, part_prefix).is_dir():
            keys = _part_keys(tables[IMAGES_TABLE], image_store.prefix)
            _write_part_plans(stage_dir, part_prefix, keys, copies, uploads)
            planned |= keys
        refs.append(ref)
    for file in uploads:
        if file.key not in planned:
            cache_path(stage_dir, DATASET_BUCKET, file.key).unlink(missing_ok=True)
    return StagedIngest(refs=refs, emptied=dict(sorted(emptied.items())))
