"""Pure nodes of the Hugging Face dense pool ingests: every decision, and no write.

``read_rows`` and ``assign_ids`` read the downloaded shards' rows; nothing here keeps their bytes.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal

import pyarrow as pa

from segdata_etl.catalog_datasets import (
    CuratedMap,
    HfShards,
    HfStagingPlan,
    PinnedTaxonomy,
    PoolFamilyState,
    ShardObject,
    StagingPlan,
    StagingRequest,
)
from segdata_etl.common import versions
from segdata_etl.common.copy_plan import StagedFile
from segdata_etl.common.labels import label_mapping_record
from segdata_etl.datasets import hf_dense
from segdata_etl.datasets.hf_dense import (
    MaskInvalid,
    RowInfo,
    image_row,
    label_counts_table,
    label_pixel_counts,
    labels_table,
    read_header,
)
from segdata_etl.pipelines import pool_keying
from segdata_etl.pool.ingest import split_by_group
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import Publishable
from segdata_spec.layout import image_prefix
from segdata_spec.manifest import SourceInfo
from segdata_spec.schema import IMAGES_SCHEMA

logger = logging.getLogger(__name__)

_PNG = "image/png"
DropReason = Literal["image_unreadable_header", "mask_invalid"]


def build_labels(
    repo: Publishable, taxonomy: PinnedTaxonomy, shards: HfShards, curated: CuratedMap
) -> tuple[pa.Table, Publishable, HfShards]:
    """Build ``labels.parquet`` from the vocabulary, the curated map and the taxonomy.

    ``repo`` and ``shards`` pass through: Kedro loads the inputs in order, so an unpublishable tree
    and an unpublished taxonomy pin are refused before any Hugging Face call, and every later node
    reads the shards from this node.
    """
    labels = labels_table(shards.vocab, curated.table, taxonomy.taxonomy.benthic_attributes)
    return labels, repo, shards


def assign_ids(shards: HfShards) -> dict[tuple[str, str], str]:
    """Describe every row from its metadata columns and assign each ``(group, stem)`` its image id.

    Raises:
        ValueError: The dataset's id policy refuses the rows, naming the colliding ones.
    """
    source = shards.source
    infos = [source.describe(row, split) for split, row in shards.iter_rows(source.meta_columns)]
    return source.assign_ids(infos)


def _read_row(
    image_id: str, info: RowInfo, image: bytes, mask: bytes, vocab_ids: Collection[int]
) -> tuple[dict[str, Any], dict[int, int]] | DropReason:
    """Return the row's ``images.parquet`` row and mask pixel counts, or why it is dropped."""
    header = read_header(image, mask)
    if header is None:
        logger.warning("dropping image %s: unreadable image or mask header", image_id)
        return "image_unreadable_header"
    try:
        counts = label_pixel_counts(mask, (header.width, header.height), vocab_ids)
    except MaskInvalid as exc:
        logger.warning("dropping image %s: invalid mask: %s", image_id, exc)
        return "mask_invalid"
    return image_row(image_id, info, image, mask, header), counts


def _dropped_by_group(
    rows: Sequence[Mapping[str, Any]], drops: Mapping[DropReason, Counter[str]]
) -> dict[str, dict[str, int]]:
    """Return each group seen in the shards with its dropped counts, 0 when none were dropped."""
    groups = sorted({row["group"] for row in rows}.union(*drops.values()))
    return {group: {reason: drops[reason][group] for reason in drops} for group in groups}


def read_rows(
    shards: HfShards, ids: Mapping[tuple[str, str], str], labels: pa.Table
) -> tuple[list[dict[str, Any]], pa.Table, dict[str, dict[str, int]]]:
    """Read every row's image and mask; keep the readable ones' rows and pixel counts, no bytes.

    A row whose image or mask header is unreadable, or whose mask fails the dense check against
    the label ids of ``labels``, is dropped with a warning and counted in its group.

    Returns:
        The ``images.parquet`` rows in shard order, ``stats/label_counts.parquet``, and each
        group's dropped counts.
    """
    source = shards.source
    vocab_ids = frozenset(labels.column("label_id").to_pylist())
    rows: list[dict[str, Any]] = []
    counts: list[tuple[str, int, int]] = []
    drops: dict[DropReason, Counter[str]] = {
        "image_unreadable_header": Counter(),
        "mask_invalid": Counter(),
    }
    for split, raw in shards.iter_rows((*source.meta_columns, "image", "label")):
        info = source.describe(raw, split)
        image_id = ids[(info.group, info.stem)]
        read = _read_row(image_id, info, raw["image"]["bytes"], raw["label"]["bytes"], vocab_ids)
        if isinstance(read, str):
            drops[read][info.group] += 1
            continue
        row, pixel_counts = read
        rows.append(row)
        counts.extend((image_id, label, n) for label, n in sorted(pixel_counts.items()))
    return rows, label_counts_table(counts), _dropped_by_group(rows, drops)


def assign_keys(
    rows: Sequence[dict[str, Any]],
    state: PoolFamilyState,
    heads: Mapping[str, tuple[int, str] | None],
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Key each row's image and mask through its group's pool index; return rows and pooled keys.

    Changed bytes of a pooled or stored object get ``<stem>~<crc8>.<ext>`` or
    ``<stem>~<crc8>_label.png``.
    """
    return pool_keying.assign_keys(
        rows, state, heads, hf_dense._suffixed_image_key, hf_dense._suffixed_mask_key
    )


def shard_objects(
    shards: HfShards, rows: Sequence[Mapping[str, Any]], pooled: frozenset[str]
) -> dict[str, list[ShardObject]]:
    """Return the image and mask of each keyed row whose key is not pooled, by image id.

    Each object's upload is keyed in the dataset bucket under the dataset's image prefix.
    """
    prefix = image_prefix(shards.source.dataset)
    objects: dict[str, list[ShardObject]] = {}
    for row in rows:
        image = ShardObject(
            "image",
            StagedFile(prefix + row["key"], row["size"], row["crc64nvme"], row["media_type"]),
        )
        mask = ShardObject(
            "label",
            StagedFile(prefix + row["mask_key"], row["mask_size"], row["mask_crc64nvme"], _PNG),
        )
        wanted = [
            obj for obj, key in ((image, row["key"]), (mask, row["mask_key"])) if key not in pooled
        ]
        if wanted:
            objects[row["image_id"]] = wanted
    return objects


def staging_request(
    *,
    shards: HfShards,
    rows: list[dict[str, Any]],
    objects: Mapping[str, Sequence[ShardObject]],
    dropped: dict[str, dict[str, int]],
    label_counts: pa.Table,
    labels: pa.Table,
    curated: CuratedMap,
    taxonomy: PinnedTaxonomy,
    repo: Publishable,
    run_command: str,
) -> StagingRequest:
    """Assemble the registry and one dense part per group; every unpooled object is an upload."""
    source = shards.source
    return StagingRequest(
        mask_files={},
        family=source.dataset,
        kind="dense",
        groups=split_by_group(
            pa.Table.from_pylist(rows, schema=IMAGES_SCHEMA),
            label_counts=label_counts,
            dropped_by_group=dropped,
            uploads=[obj.file for wanted in objects.values() for obj in wanted],
        ),
        labels=labels,
        label_mapping=label_mapping_record(
            labels,
            sha256=curated.source.sha256,
            path=curated.source.path,
            git_sha=repo.git.sha,
        ),
        taxonomy=taxonomy.pin,
        image_store=versions.image_store(DATASET_BUCKET, source.dataset),
        source=SourceInfo(
            type="huggingface",
            uri=f"hf://datasets/{source.repo}",
            revision=source.revision,
            citation=source.citation,
            license=source.license,
        ),
        release_dropped=None,
        command=run_command,
        repo=repo,
    )


def shard_staging(
    plan: StagingPlan,
    shards: HfShards,
    ids: dict[tuple[str, str], str],
    objects: dict[str, list[ShardObject]],
) -> HfStagingPlan:
    """Bundle the plan with the shards and the objects the save reads from them."""
    return HfStagingPlan(plan=plan, shards=shards, ids=ids, objects=objects)
