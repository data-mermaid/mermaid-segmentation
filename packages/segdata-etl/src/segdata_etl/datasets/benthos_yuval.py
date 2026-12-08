"""The prepare node of the dense ``benthos_yuval`` pool ingest: tiles and masks, one group per site."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import PurePosixPath

import pandas as pd
import pyarrow as pa

from segdata_etl.common.ingested import IngestedDataset
from segdata_etl.datasets import external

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
