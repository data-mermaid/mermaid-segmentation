"""The prepare node of the ``pacific_labeled_corals`` pool ingest: points and images, one group per site."""

from __future__ import annotations

from dataclasses import replace
from pathlib import PurePosixPath
from typing import Any

import pandas as pd
import pyarrow as pa

from segdata_etl.common.ingested import IngestedDataset
from segdata_etl.datasets import external

ANNOTATORS = ("archived", "host", *(f"visitor{i}" for i in range(1, 6)))
_IMAGES_FOLDER = "images"
_SHOWN = 5


def pacific_identity(key: str) -> tuple[str, str] | None:
    """Identify ``images/<site>/<subset>/<image_id>.<ext>`` as ``(image_id, site)``.

    Returns None for a key off ``images/``.

    Raises:
        ValueError: A key under ``images/`` is not exactly two folders deep.
    """
    parts = PurePosixPath(key).parts
    if parts[0] != _IMAGES_FOLDER:
        return None
    if len(parts) != 4:
        raise ValueError(f"ingested image {key!r} is not at images/<site>/<subset>/<file>")
    return PurePosixPath(parts[3]).stem, parts[1]


def _long_annotations(annotations: pd.DataFrame) -> pd.DataFrame:
    """Return one row per non-null annotator column per position, ``annotator`` = column name.

    Rows keep the ingested row order, then the ``ANNOTATORS`` order within a position.
    """
    melted = annotations.reset_index(names="_position").melt(
        id_vars=["_position", "image_id", "row", "col"],
        value_vars=list(ANNOTATORS),
        var_name="annotator",
        value_name="source_label_name",
    )
    melted = melted.dropna(subset=["source_label_name"])
    rank = melted["annotator"].map({name: i for i, name in enumerate(ANNOTATORS)})
    order = melted.assign(_rank=rank).sort_values(["_position", "_rank"], kind="stable")
    return order.drop(columns=["_position", "_rank"]).reset_index(drop=True)


def _image_attrs(annotations: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Return ``{"subset", "raw_imageid"}`` per image id from the ingested annotations.

    Raises:
        ValueError: An image id carries more than one ``(subset, raw_imageid)`` pair.
    """
    pairs = annotations[["image_id", "subset", "raw_imageid"]].drop_duplicates()
    repeated = sorted(set(pairs["image_id"][pairs["image_id"].duplicated()]))
    if repeated:
        raise ValueError(f"images with several (subset, raw_imageid) pairs: {repeated[:5]}")
    return {
        str(image_id): {"subset": str(subset), "raw_imageid": int(raw)}
        for image_id, subset, raw in pairs.itertuples(index=False)
    }


def _require_unique_positions(annotations: pd.DataFrame) -> None:
    """Refuse a ``(image_id, row, col)`` that appears on more than one ingested row.

    Raises:
        ValueError: Some position is duplicated; the message gives the count and the first few.
    """
    duplicated = annotations.loc[
        annotations.duplicated(["image_id", "row", "col"], keep=False), ["image_id", "row", "col"]
    ].drop_duplicates()
    if len(duplicated):
        first = list(duplicated.head(_SHOWN).itertuples(index=False, name=None))
        raise ValueError(f"{len(duplicated)} duplicated positions (image_id, row, col): {first}")


def build_points_and_images(
    ingested: IngestedDataset, labels: pa.Table
) -> tuple[pa.Table, list[external.IngestedImage]]:
    """Build the long-form points and list the images with their attrs, refusing any mismatch.

    Raises:
        ValueError: A position is duplicated, the annotated (site, subset, image_id) triples differ
            from the ingested images, an image carries several (subset, raw_imageid) pairs, or a
            point names a class not in ``classes.json`` or a label id not in ``labels``.
    """
    annotations = ingested.annotations
    points = external.build_points(_long_annotations(annotations), ingested.classes)
    _require_unique_positions(annotations)
    images = external.ingested_images(ingested.objects, pacific_identity)
    external.require_same_ids(
        {(image.group, PurePosixPath(image.key).parts[2], image.image_id) for image in images},
        set(
            zip(*(annotations[c].astype(str) for c in ("site", "subset", "image_id")), strict=True)
        ),
        what="pacific images",
    )
    attrs = _image_attrs(annotations)
    images = [replace(image, attrs=attrs[image.image_id]) for image in images]
    external.require_known_labels(points, labels)
    return points, images
