"""Pure nodes of the external pool ingests: every decision, and no read or write."""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any, Literal

import pandas as pd
import pyarrow as pa

from segdata_etl.catalog_datasets import (
    CuratedMap,
    PinnedTaxonomy,
    PoolFamilyState,
    StagingPlan,
    StagingRequest,
)
from segdata_etl.common import versions
from segdata_etl.common.copy_plan import ImageOutcome, StagedFile, copy_plan
from segdata_etl.common.ingested import IngestedDataset, source_info
from segdata_etl.common.labels import label_mapping_record
from segdata_etl.common.points import drop_points_outside
from segdata_etl.common.s3_objects import md5_hex
from segdata_etl.datasets import external
from segdata_etl.datasets.external import IngestedImage, IngestedProbe
from segdata_etl.datasets.hf_dense import MaskInvalid, label_pixel_counts
from segdata_etl.pool.index import (
    IMAGE_COLUMNS,
    MASK_COLUMNS,
    PoolIndex,
    assign_pool_keys,
    match_candidates,
    matched_ids,
    pool_index,
    pooled_keys,
    stored_row_ids,
)
from segdata_etl.pool.ingest import StagedIngest, plan_ingest, split_by_group
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import Publishable
from segdata_spec.layout import image_prefix
from segdata_spec.s3 import crc64nvme_b64
from segdata_spec.schema import IMAGES_SCHEMA, LABEL_COUNTS_SCHEMA

_EMPTY_INDEX = pool_index(IMAGES_SCHEMA.empty_table(), frozenset())
_PNG = "image/png"


class EmptiedGroups(RuntimeError):
    """Some group lost every image, so no part was staged for it; the others were staged."""


def build_labels(
    repo: Publishable, ingested: IngestedDataset, curated: CuratedMap, taxonomy: PinnedTaxonomy
) -> tuple[pa.Table, Publishable]:
    """Build ``labels.parquet`` from ``classes.json``, the curated map and the taxonomy.

    ``repo`` passes through: loading it as this node's input refuses an unpublishable tree before
    any image is read.
    """
    labels = external.build_labels(
        ingested.classes, curated.table, taxonomy.taxonomy.benthic_attributes
    )
    return labels, repo


def _group_folder_points_and_images(
    ingested: IngestedDataset,
    labels: pa.Table,
    annotated_ids: Callable[[pd.DataFrame], Iterable[tuple[str, str]]],
    what: str,
) -> tuple[pa.Table, list[IngestedImage]]:
    """Build the points and list the ``images/<group>/<image_id>.<ext>`` images; refuse a mismatch.

    ``annotated_ids`` maps the annotations to the ``(group, image_id)`` pairs they name.

    Raises:
        ValueError: The annotated pairs differ from the ingested images, or a point names a class
            not in ``classes.json`` or a label id not in ``labels``.
    """
    annotations = ingested.annotations
    points = external.build_points(annotations.assign(annotator="default"), ingested.classes)
    images = external.ingested_images(ingested.objects, external.group_folder_identity)
    external.require_same_ids(
        {(image.group, image.image_id) for image in images},
        set(annotated_ids(annotations)),
        what=what,
    )
    external.require_known_labels(points, labels)
    return points, images


def catlin_points_and_images(
    ingested: IngestedDataset, labels: pa.Table
) -> tuple[pa.Table, list[IngestedImage]]:
    """Build the Catlin points and images, one group per region."""
    return _group_folder_points_and_images(
        ingested,
        labels,
        lambda annotations: zip(annotations["region"], annotations["image_id"], strict=True),
        "catlin images",
    )


def moorea_points_and_images(
    ingested: IngestedDataset, labels: pa.Table
) -> tuple[pa.Table, list[IngestedImage]]:
    """Build the Moorea points and images, one group per year."""
    return _group_folder_points_and_images(
        ingested,
        labels,
        lambda annotations: zip(
            annotations["year"].astype(str), annotations["image_id"].astype(str), strict=True
        ),
        "moorea images",
    )


def drop_unusable(
    points: pa.Table, images: Sequence[IngestedImage], outcomes: Sequence[ImageOutcome]
) -> tuple[pa.Table, IngestedProbe, dict[str, dict[str, int]]]:
    """Drop the unreadable images and the points outside their image; count the drops by group."""
    probe = external.probe_from_outcomes(images, outcomes)
    points = external.drop_unreadable_points(points, probe)
    points, out_of_bounds, emptied = drop_points_outside(points, external.probe_sizes(probe))
    dropped = external.drops_by_group(images, probe.unreadable, out_of_bounds, emptied)
    return points, external.drop_emptied_images(probe, emptied), dropped


def drop_unreadable(
    images: Sequence[IngestedImage], outcomes: Sequence[ImageOutcome]
) -> tuple[IngestedProbe, list[IngestedImage], dict[str, dict[str, int]]]:
    """Drop the unreadable tiles; return the probe, the readable tiles and the drops by group."""
    probe = external.probe_from_outcomes(images, outcomes)
    return probe, probe.images, external.drops_by_group(images, probe.unreadable, {}, ())


def mask_label_counts(
    probe: IngestedProbe,
    masks: Mapping[str, bytes],
    tile_labels: Mapping[str, set[int]],
    label_ids: Collection[int],
) -> pa.Table:
    """Build ``stats/label_counts.parquet``: mask pixels per ``(image_id, label_id)``, no 0.

    Each mask must pass the shared dense check and list exactly the labels its tile's rows list.

    Raises:
        ValueError: The first bad tile, naming its image id and the disagreement.
    """
    checked: dict[str, dict[int, int]] = {}
    for image in probe.images:
        size = (probe.sniffed[image.key].width, probe.sniffed[image.key].height)
        try:
            counts = label_pixel_counts(masks[image.image_id], size, label_ids)
        except MaskInvalid as exc:
            raise ValueError(f"tile {image.image_id}: {exc}") from exc
        listed = tile_labels[image.image_id]
        if set(counts) != listed:
            raise ValueError(
                f"tile {image.image_id}: mask labels {sorted(counts)} differ from the ingested "
                f"rows' labels {sorted(listed)}"
            )
        checked[image.image_id] = counts
    rows = [
        {"image_id": image_id, "label_id": label_id, "n": n}
        for image_id in sorted(checked)
        for label_id, n in sorted(checked[image_id].items())
    ]
    return pa.Table.from_pylist(rows, schema=LABEL_COUNTS_SCHEMA)


def with_mask_columns(probe: IngestedProbe, masks: Mapping[str, bytes]) -> IngestedProbe:
    """Return ``probe`` with each row's ``mask_*`` columns set for the mask bytes staged for it."""
    rows = {
        image.image_id: {
            **probe.rows[image.image_id],
            "mask_key": f"{image.group}/{image.image_id}_mask.png",
            "mask_etag": md5_hex(masks[image.image_id]),
            "mask_size": len(masks[image.image_id]),
            "mask_crc64nvme": crc64nvme_b64(masks[image.image_id]),
        }
        for image in probe.images
    }
    return replace(probe, rows=rows)


def _rows_by_group(probe: IngestedProbe) -> dict[str, list[dict[str, Any]]]:
    by_group: dict[str, list[dict[str, Any]]] = {}
    for image in probe.images:
        by_group.setdefault(image.group, []).append(probe.rows[image.image_id])
    return dict(sorted(by_group.items()))


def _index(state: PoolFamilyState, group: str) -> PoolIndex:
    """A group with no staged or published part indexes no image."""
    return state.indexes.get(group, _EMPTY_INDEX)


def _masked(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [row for row in rows if row["mask_key"] is not None]


def _suffixed_mask_key(row: Mapping[str, Any], suffix: str) -> str:
    return f"{row['group']}/{row['image_id']}~{suffix}_mask.png"


def _candidate_keys(
    rows: Sequence[Mapping[str, Any]],
    held: Mapping[str, tuple[str, int, str | None]],
    stems: frozenset[str],
    columns: tuple[str, str, str],
) -> list[str]:
    stored = stored_row_ids(rows, stems, columns=columns)
    return [row[columns[0]] for row in match_candidates(rows, held, stored)]


def stored_keys_to_check(probe: IngestedProbe, state: PoolFamilyState) -> list[str]:
    """Return the keys the image store holds for images or masks the pool index lacks.

    A HEAD settles each.
    """
    keys = []
    for group, rows in _rows_by_group(probe).items():
        index = _index(state, group)
        keys += _candidate_keys(rows, index.objects, state.stems, IMAGE_COLUMNS)
        keys += _candidate_keys(_masked(rows), index.masks, state.stems, MASK_COLUMNS)
    return keys


def _pool_keys(
    rows: Sequence[Mapping[str, Any]],
    held: Mapping[str, tuple[str, int, str | None]],
    published: frozenset[str],
    stems: frozenset[str],
    heads: Mapping[str, tuple[int, str] | None],
    make_key: Callable[[Mapping[str, Any], str], str],
    columns: tuple[str, str, str],
) -> tuple[list[str], set[str]]:
    """Key the object ``columns`` name of each row through the pool; return the keys and the pooled."""
    stored = stored_row_ids(rows, stems, columns=columns)
    matches = matched_ids(match_candidates(rows, held, stored), heads, columns=columns)
    keys = assign_pool_keys(rows, held, stored, matches, make_key, columns=columns)
    return keys, pooled_keys(rows, keys, published, matches)


def _key_group(
    rows: Sequence[dict[str, Any]],
    index: PoolIndex,
    stems: frozenset[str],
    heads: Mapping[str, tuple[int, str] | None],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Key one group's images, then the masks of its masked rows; return the rows and the pooled."""
    keys, pooled = _pool_keys(
        rows,
        index.objects,
        index.published_keys,
        stems,
        heads,
        external.suffixed_image_key,
        IMAGE_COLUMNS,
    )
    keyed = [{**row, "key": key} for row, key in zip(rows, keys, strict=True)]
    masked = _masked(keyed)
    mask_keys, mask_pooled = _pool_keys(
        masked, index.masks, index.published_keys, stems, heads, _suffixed_mask_key, MASK_COLUMNS
    )
    for row, mask_key in zip(masked, mask_keys, strict=True):
        row["mask_key"] = mask_key
    return keyed, pooled | mask_pooled


def assign_keys(
    probe: IngestedProbe,
    state: PoolFamilyState,
    heads: Mapping[str, tuple[int, str] | None],
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Key each kept image, and its mask, through its group's pool index; return rows and pooled keys.

    Equal bytes keep the pooled key; other bytes of a pooled or stored object get a ``~<crc8>``
    key. A key is pooled when a published part names it or the store holds equal bytes there.
    """
    keyed: dict[str, dict[str, Any]] = {}
    pooled: set[str] = set()
    for group, rows in _rows_by_group(probe).items():
        group_rows, group_pooled = _key_group(rows, _index(state, group), state.stems, heads)
        pooled |= group_pooled
        keyed.update((row["image_id"], row) for row in group_rows)
    return [keyed[image.image_id] for image in probe.images], frozenset(pooled)


def _mask_files(
    family: str,
    rows: Sequence[Mapping[str, Any]],
    pooled: frozenset[str],
    masks: Mapping[str, bytes],
) -> dict[str, bytes]:
    """Return the bytes of each row's mask whose key is not pooled, by dataset-bucket key."""
    return {
        image_prefix(family) + row["mask_key"]: masks[row["image_id"]]
        for row in rows
        if row["mask_key"] not in pooled
    }


def staging_request(
    *,
    family: str,
    kind: Literal["points", "dense"],
    rows: list[dict[str, Any]],
    pooled: frozenset[str],
    dropped: dict[str, dict[str, int]],
    probe: IngestedProbe,
    ingested: IngestedDataset,
    labels: pa.Table,
    curated: CuratedMap,
    taxonomy: PinnedTaxonomy,
    repo: Publishable,
    run_command: str,
    points: pa.Table | None = None,
    label_counts: pa.Table | None = None,
    masks: Mapping[str, bytes] | None = None,
) -> StagingRequest:
    """Assemble the registry and one part per group of ``family``.

    ``points`` for a points family, or ``label_counts`` and ``masks`` for a dense one. Each
    unpooled image is a planned copy; each unpooled mask is staged and planned as an upload.
    """
    source_keys = {image.image_id: ingested.prefix + image.key for image in probe.images}
    mask_files = {} if masks is None else _mask_files(family, rows, pooled, masks)
    return StagingRequest(
        mask_files=mask_files,
        family=family,
        kind=kind,
        groups=split_by_group(
            pa.Table.from_pylist(rows, schema=IMAGES_SCHEMA),
            points,
            label_counts,
            dropped_by_group=dropped,
            copies=copy_plan(
                [row for row in rows if row["key"] not in pooled],
                src_bucket=ingested.bucket,
                src_key=lambda row: source_keys[row["image_id"]],
                dst_prefix=image_prefix(family),
            ),
            uploads=[
                StagedFile(key, len(mask), crc64nvme_b64(mask), _PNG)
                for key, mask in mask_files.items()
            ],
        ),
        labels=labels,
        label_mapping=label_mapping_record(
            labels,
            sha256=curated.source.sha256,
            path=curated.source.path,
            git_sha=repo.git.sha,
        ),
        taxonomy=taxonomy.pin,
        image_store=versions.image_store(DATASET_BUCKET, family),
        source=source_info(ingested),
        release_dropped=ingested.manifest.ingestion.dropped,
        command=run_command,
        repo=repo,
    )


def plan_staging(
    request: StagingRequest, pool_state: PoolFamilyState, clock: datetime
) -> StagingPlan:
    """Plan the request's registry and parts against the family's snapshot, new ones at ``clock``.

    Raises:
        SchemaValidationError: The labels do not extend the family's newest registry, or a table
            fails its schema.
        ValueError: A group is not a group segment, or repeats or differs only by case from
            another group or a staged or published group of the family.
        ObjectExists: A new part's or the registry's ingest_id is already held by an older
            ingest created the same day.
    """
    return StagingPlan(
        mask_files=request.mask_files,
        source=request.source,
        command=request.command,
        repo=request.repo,
        ingest=plan_ingest(
            pool_state.snapshot,
            kind=request.kind,
            groups=request.groups,
            labels=request.labels,
            label_mapping=request.label_mapping,
            taxonomy=request.taxonomy,
            image_store=request.image_store,
            release_dropped=request.release_dropped,
            now=clock,
        ),
    )


def refuse_emptied(staged: StagedIngest) -> None:
    """Fail the run, after the other groups are staged, when a group lost every image.

    Raises:
        EmptiedGroups: A group's images were all dropped; each such group and its counts are named.
    """
    if staged.emptied:
        raise EmptiedGroups(f"every image was dropped, no part staged: {staged.emptied}")
