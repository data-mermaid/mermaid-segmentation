"""Pure nodes of the ``catlin_seaview`` pool ingest: every decision, and no read or write."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pyarrow as pa

from segdata_etl.catalog_datasets import (
    CuratedMap,
    PinnedTaxonomy,
    PoolFamilyState,
    StagingRequest,
)
from segdata_etl.common import versions
from segdata_etl.common.copy_plan import ImageOutcome, copy_plan
from segdata_etl.common.ingested import IngestedDataset, source_info
from segdata_etl.common.labels import label_mapping_record
from segdata_etl.common.points import drop_points_outside
from segdata_etl.datasets import external
from segdata_etl.datasets.external import IngestedImage, IngestedProbe
from segdata_etl.pool.index import (
    PoolIndex,
    assign_pool_keys,
    match_candidates,
    matched_ids,
    pool_index,
    pooled_keys,
    stored_row_ids,
)
from segdata_etl.pool.ingest import StagedIngest, split_by_group
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import Publishable
from segdata_spec.layout import image_prefix
from segdata_spec.schema import IMAGES_SCHEMA

DATASET = "catlin_seaview"
IMAGE_PREFIX = image_prefix(DATASET)
_EMPTY_INDEX = pool_index(IMAGES_SCHEMA.empty_table(), frozenset())


class EmptiedGroups(RuntimeError):
    """Some group lost every image, so no part was staged for it; the others were staged."""


def build_labels(
    ingested: IngestedDataset, curated: CuratedMap, taxonomy: PinnedTaxonomy, repo: Publishable
) -> tuple[pa.Table, Publishable]:
    """Build ``labels.parquet`` from ``classes.json``, the curated map and the taxonomy.

    ``repo`` passes through: loading it as this node's input refuses an unpublishable tree before
    any image is read.
    """
    labels = external.build_labels(
        ingested.classes, curated.table, taxonomy.taxonomy.benthic_attributes
    )
    return labels, repo


def build_points_and_images(
    ingested: IngestedDataset, labels: pa.Table
) -> tuple[pa.Table, list[IngestedImage]]:
    """Build the points and list the images, refusing any mismatch between them and the labels.

    Raises:
        ValueError: The annotated (region, image_id) pairs differ from the ingested images, or a
            point names a class not in ``classes.json`` or a label id not in ``labels``.
    """
    annotations = ingested.annotations
    points = external.build_points(annotations.assign(annotator="default"), ingested.classes)
    images = external.ingested_images(ingested.objects, external.group_folder_identity)
    external.require_same_ids(
        {(image.group, image.image_id) for image in images},
        set(zip(annotations["region"], annotations["image_id"], strict=True)),
        what="catlin images",
    )
    external.require_known_labels(points, labels)
    return points, images


def drop_unusable(
    points: pa.Table, images: Sequence[IngestedImage], outcomes: Sequence[ImageOutcome]
) -> tuple[pa.Table, IngestedProbe, dict[str, dict[str, int]]]:
    """Drop the unreadable images and the points outside their image; count the drops by group."""
    probe = external.probe_from_outcomes(images, outcomes)
    points = external.drop_unreadable_points(points, probe)
    points, out_of_bounds, emptied = drop_points_outside(points, external.probe_sizes(probe))
    dropped = external.drops_by_group(images, probe.unreadable, out_of_bounds, emptied)
    return points, external.drop_emptied_images(probe, emptied), dropped


def _rows_by_group(probe: IngestedProbe) -> dict[str, list[dict[str, Any]]]:
    by_group: dict[str, list[dict[str, Any]]] = {}
    for image in probe.images:
        by_group.setdefault(image.group, []).append(probe.rows[image.image_id])
    return dict(sorted(by_group.items()))


def _index(state: PoolFamilyState, group: str) -> PoolIndex:
    """A group with no staged or published part indexes no image."""
    return state.indexes.get(group, _EMPTY_INDEX)


def stored_keys_to_check(probe: IngestedProbe, state: PoolFamilyState) -> list[str]:
    """Return the keys the image store holds for images its pool index lacks: a HEAD settles each."""
    keys = []
    for group, rows in _rows_by_group(probe).items():
        stored = stored_row_ids(rows, state.stems)
        keys += [row["key"] for row in match_candidates(rows, _index(state, group).objects, stored)]
    return keys


def assign_keys(
    probe: IngestedProbe,
    state: PoolFamilyState,
    heads: Mapping[str, tuple[int, str] | None],
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Key each kept image through its group's pool index; return the rows and the pooled keys.

    Equal bytes keep the pooled key; other bytes of a pooled or stored image get a ``~<crc8>``
    key. A key is pooled when a published part names it or the store holds equal bytes there.
    """
    keyed: dict[str, dict[str, Any]] = {}
    pooled: set[str] = set()
    for group, rows in _rows_by_group(probe).items():
        index = _index(state, group)
        stored = stored_row_ids(rows, state.stems)
        matches = matched_ids(match_candidates(rows, index.objects, stored), heads)
        keys = assign_pool_keys(rows, index.objects, stored, matches, external.suffixed_image_key)
        pooled |= pooled_keys(rows, keys, index.published_keys, matches)
        keyed.update(
            (row["image_id"], {**row, "key": key}) for row, key in zip(rows, keys, strict=True)
        )
    return [keyed[image.image_id] for image in probe.images], frozenset(pooled)


def staging_request(
    *,
    rows: list[dict[str, Any]],
    pooled: frozenset[str],
    points: pa.Table,
    dropped: dict[str, dict[str, int]],
    probe: IngestedProbe,
    ingested: IngestedDataset,
    labels: pa.Table,
    curated: CuratedMap,
    taxonomy: PinnedTaxonomy,
    repo: Publishable,
    run_command: str,
) -> StagingRequest:
    """Assemble the registry and one part per region; each unpooled image is a planned copy."""
    source_keys = {image.image_id: ingested.prefix + image.key for image in probe.images}
    return StagingRequest(
        family=DATASET,
        kind="points",
        groups=split_by_group(
            pa.Table.from_pylist(rows, schema=IMAGES_SCHEMA),
            points,
            dropped_by_group=dropped,
            copies=copy_plan(
                [row for row in rows if row["key"] not in pooled],
                src_bucket=ingested.bucket,
                src_key=lambda row: source_keys[row["image_id"]],
                dst_prefix=IMAGE_PREFIX,
            ),
        ),
        labels=labels,
        label_mapping=label_mapping_record(
            labels,
            sha256=curated.source.sha256,
            path=curated.source.path,
            git_sha=repo.git.sha,
        ),
        taxonomy=taxonomy.pin,
        image_store=versions.image_store(DATASET_BUCKET, DATASET),
        source=source_info(ingested),
        release_dropped=ingested.manifest.ingestion.dropped,
        command=run_command,
        repo=repo,
    )


def refuse_emptied(staged: StagedIngest) -> None:
    """Fail the run, after the other groups are staged, when a group lost every image.

    Raises:
        EmptiedGroups: A group's images were all dropped; each such group and its counts are named.
    """
    if staged.emptied:
        raise EmptiedGroups(f"every image was dropped, no part staged: {staged.emptied}")
