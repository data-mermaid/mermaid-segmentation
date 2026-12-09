"""The Benthos Yuval dataset: dense tiles per site, each with its mask under ``labels/``."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath
from typing import Any

import pandas as pd
import pyarrow as pa
from botocore.exceptions import ClientError

from segdata_etl.common.ingested import IngestedDataset
from segdata_etl.common.s3_objects import SourceChanged
from segdata_etl.datasets import external
from segdata_etl.datasets.hf_dense import MaskInvalid, label_pixel_counts
from segdata_spec.s3 import is_precondition_failed
from segdata_spec.schema import LABEL_COUNTS_SCHEMA

DATASET = "benthos_yuval"
_IMAGES_FOLDER = "images"
_MASKS_FOLDER = "labels"
_UNLABELED = 0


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
