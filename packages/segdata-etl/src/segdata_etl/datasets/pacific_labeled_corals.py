"""``segdata build pacific_labeled_corals``: one group per site, long-form points per annotator."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import PurePosixPath
from typing import Any

import pandas as pd

from segdata_etl.common.points import drop_points_outside
from segdata_etl.datasets import external
from segdata_spec.schema import count_labels

DATASET = "pacific_labeled_corals"
CITATION = (
    "Beijbom, O., Edmunds, P. J., Roelfsema, C., Smith, J., Kline, D. I., Neal, B. P., "
    "Dunlap, M. J., Moriarty, V., Fan, T.-Y., Tan, C.-J., Chan, S., Treibitz, T., Gamst, A., "
    "Mitchell, B. G., Kriegman, D. (2015). Towards Automated Annotation of Benthic Survey "
    "Images: Variability of Human Experts and Operational Modes of Automation. PLOS ONE, "
    "10(7): e0130312."
)
LICENSE = "CC0 1.0 (Dryad)"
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


def add_build_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared external-build options; Pacific needs no others."""
    external.add_build_arguments(parser)


def build(args: argparse.Namespace, client: Any) -> int:
    """Stage a ``pacific_labeled_corals`` version, one group per site.

    Points are long form, one row per annotator label.

    Returns:
        0 once the version is staged.

    Raises:
        PublishRefused: The pinned taxonomy is not published.
        ValueError: A position repeats, or the annotations and the ingested images disagree.
    """
    inputs = external.read_external_inputs(args, client, DATASET)
    ingested = inputs.ingested
    points = external.build_points(_long_annotations(ingested.annotations), ingested.classes)
    _require_unique_positions(ingested.annotations)
    images = external.ingested_images(ingested.objects, pacific_identity)
    external.require_same_ids(
        {(image.group, PurePosixPath(image.key).parts[2], image.image_id) for image in images},
        set(
            zip(
                *(ingested.annotations[c].astype(str) for c in ("site", "subset", "image_id")),
                strict=True,
            )
        ),
        what="pacific images",
    )
    attrs = _image_attrs(ingested.annotations)
    images = [replace(image, attrs=attrs[image.image_id]) for image in images]
    external.require_known_labels(points, inputs.labels)
    probe = external.probe_ingested_images(client, images, ingested=ingested, workers=args.workers)
    points = external.drop_unreadable_points(points, probe)
    # Bounds depend only on (image_id, row, col), so a position leaves with all its annotator
    # rows; points_out_of_bounds counts point rows.
    points, out_of_bounds, emptied = drop_points_outside(points, external.probe_sizes(probe))
    external.stage_external_version(
        args,
        client,
        dataset=DATASET,
        kind="points",
        inputs=inputs,
        citation=CITATION,
        source_license=LICENSE,
        points=points,
        label_counts=count_labels(points),
        probe=external.drop_emptied_images(probe, emptied),
        dropped_by_group=external.drops_by_group(images, probe.unreadable, out_of_bounds, emptied),
    )
    return 0
