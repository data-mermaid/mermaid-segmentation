"""``segdata pool ingest benthos_yuval``: stage a dense pool part per site of the ingested Benthos tiles and masks."""

from __future__ import annotations

import argparse
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import PurePosixPath
from typing import Any

import pandas as pd
import pyarrow as pa
from botocore.exceptions import ClientError

from segdata_etl.common.ingested import IngestedDataset
from segdata_etl.common.labels import label_mapping_record
from segdata_etl.common.s3_objects import SourceChanged
from segdata_etl.datasets import external
from segdata_etl.datasets.hf_dense import MaskInvalid, label_pixel_counts
from segdata_etl.label_maps.curated import curated_source
from segdata_spec.s3 import is_precondition_failed
from segdata_spec.schema import LABEL_COUNTS_SCHEMA

DATASET = "benthos_yuval"
_IMAGES_FOLDER = "images"
_MASKS_FOLDER = "labels"
_UNLABELED = 0


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared external-ingest options; Benthos needs no others."""
    external.add_build_arguments(parser)


def benthos_identity(key: str) -> tuple[str, str] | None:
    """Identify ``images/<site>/<y0>_<x0>.png`` as ``("<site>_<y0>_<x0>", site)``.

    Returns None for a key off ``images/``.

    Raises:
        ValueError: A key under ``images/`` is not exactly one folder deep.
    """
    parts = PurePosixPath(key).parts
    if parts[0] != _IMAGES_FOLDER:
        return None
    if len(parts) != 3:
        raise ValueError(f"ingested image {key!r} is not at images/<site>/<file>")
    site = parts[1]
    return f"{site}_{PurePosixPath(parts[2]).stem}", site


def _tile_ids(annotations: pd.DataFrame) -> pd.Series:
    return annotations["site"].astype(str) + "_" + annotations["image_id"].astype(str)


def _tile_labels(annotations: pd.DataFrame, classes: Mapping[str, int]) -> dict[str, set[int]]:
    """Return the label ids the ingested rows list per tile id, ``unlabeled`` left out.

    Raises:
        ValueError: A ``source_label_name`` is not in ``classes.json``.
    """
    unknown = sorted(set(annotations["source_label_name"]) - set(classes))
    if unknown:
        raise ValueError(f"label names not in classes.json: {unknown}")
    labels: dict[str, set[int]] = {}
    for tile_id, name in zip(_tile_ids(annotations), annotations["source_label_name"], strict=True):
        labels.setdefault(tile_id, set())
        if classes[name] != _UNLABELED:
            labels[tile_id].add(classes[name])
    return labels


def build_tiles_and_images(
    ingested: IngestedDataset, labels: pa.Table
) -> tuple[dict[str, set[int]], list[int], list[external.IngestedImage]]:
    """List the tiles with their mask keys, and each tile's listed labels; refuse any mismatch.

    Returns the label ids each tile's rows list, the ids of ``labels`` a mask may hold, and the
    tiles.

    Raises:
        ValueError: The annotated tile ids differ from the ingested tiles, the ingested masks
            differ from the tiles' mask keys, or a row names a class not in ``classes.json``.
    """
    images = [
        replace(image, mask_key=f"{_MASKS_FOLDER}/{image.group}/{PurePosixPath(image.key).name}")
        for image in external.ingested_images(ingested.objects, benthos_identity)
    ]
    external.require_same_ids(
        {image.image_id for image in images},
        set(_tile_ids(ingested.annotations)),
        what="benthos tiles",
    )
    external.require_same_ids(
        {key for key in ingested.objects if PurePosixPath(key).parts[0] == _MASKS_FOLDER},
        {str(image.mask_key) for image in images},
        what="benthos masks",
    )
    tile_labels = _tile_labels(ingested.annotations, ingested.classes)
    return tile_labels, labels.column("label_id").to_pylist(), images


def _read_masks(
    client: Any,
    images: Sequence[external.IngestedImage],
    *,
    ingested: IngestedDataset,
    workers: int,
) -> dict[str, bytes]:
    """Download each tile's ingested mask on ``workers`` threads, keyed by image id.

    Raises:
        SourceChanged: A mask's ETag differs from the listing.
    """

    def read(image: external.IngestedImage) -> bytes:
        key = ingested.prefix + str(image.mask_key)
        etag = ingested.objects[str(image.mask_key)].etag
        try:
            data: bytes = client.get_object(Bucket=ingested.bucket, Key=key, IfMatch=f'"{etag}"')[
                "Body"
            ].read()
        except ClientError as exc:
            if is_precondition_failed(exc):
                raise SourceChanged(
                    f"s3://{ingested.bucket}/{key} changed since it was listed"
                ) from exc
            raise
        return data

    with ThreadPoolExecutor(max_workers=workers) as pool:
        masks = list(pool.map(read, images))
    return {image.image_id: mask for image, mask in zip(images, masks, strict=True)}


def _checked_counts(
    images: Sequence[external.IngestedImage],
    sniffed: Mapping[str, external.ImageHeader],
    masks: Mapping[str, bytes],
    tile_labels: Mapping[str, set[int]],
    label_ids: Collection[int],
) -> dict[str, dict[int, int]]:
    """Return each tile's mask pixels per label, 0 left out, once its mask passes both checks.

    A mask must pass the shared dense check and list exactly the labels its tile's rows list.

    Raises:
        ValueError: The first bad tile, naming its image id and the disagreement.
    """
    checked: dict[str, dict[int, int]] = {}
    for image in images:
        size = (sniffed[image.key].width, sniffed[image.key].height)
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
    return checked


def _mask_label_counts(stats: Mapping[str, Mapping[int, int]]) -> pa.Table:
    """Build ``stats/label_counts.parquet``: mask pixels per ``(image_id, label_id)``, no 0."""
    rows = [
        {"image_id": image_id, "label_id": label_id, "n": n}
        for image_id in sorted(stats)
        for label_id, n in sorted(stats[image_id].items())
    ]
    return pa.Table.from_pylist(rows, schema=LABEL_COUNTS_SCHEMA)


def run(args: argparse.Namespace, client: Any) -> int:
    """Stage a dense ``benthos_yuval`` pool part per site and the family's label registry.

    Every kept tile's mask is downloaded and checked before anything is staged; the masks are
    staged for upload and the tiles planned as copies.

    Returns:
        0 when every group's part is staged or reused, 1 when some group lost every image.

    Raises:
        PublishRefused: The git tree is dirty or unpushed.
    """
    inputs = external.read_external_inputs(args, client, DATASET)
    repo, ingested, source = inputs.repo, inputs.ingested, inputs.source
    mapping_file = curated_source(DATASET)
    labels = inputs.labels
    images = [
        replace(image, mask_key=f"{_MASKS_FOLDER}/{image.group}/{PurePosixPath(image.key).name}")
        for image in external.ingested_images(ingested.objects, benthos_identity)
    ]
    external.require_same_ids(
        {image.image_id for image in images},
        set(_tile_ids(ingested.annotations)),
        what="benthos tiles",
    )
    external.require_same_ids(
        {key for key in ingested.objects if PurePosixPath(key).parts[0] == _MASKS_FOLDER},
        {str(image.mask_key) for image in images},
        what="benthos masks",
    )
    tile_labels = _tile_labels(ingested.annotations, ingested.classes)
    probe = external.probe_ingested_images(client, images, ingested=ingested, workers=args.workers)
    masks = _read_masks(client, probe.images, ingested=ingested, workers=args.workers)
    label_ids = labels.column("label_id").to_pylist()
    stats = _checked_counts(probe.images, probe.sniffed, masks, tile_labels, label_ids)
    return external.stage_external_ingest(
        dataset=DATASET,
        kind="dense",
        labels=labels,
        label_counts=_mask_label_counts(stats),
        source=source,
        label_mapping=label_mapping_record(
            labels,
            sha256=mapping_file.sha256,
            path=mapping_file.path,
            git_sha=repo.git.sha,
        ),
        dropped_by_group=external.drops_by_group(images, probe.unreadable, {}, ()),
        repo=repo,
        client=client,
        probe=probe,
        ingested=ingested,
        args=args,
        masks=masks,
    )
