"""``segdata build catlin_seaview``: its images sit at ``images/<region>/<image_id>.<ext>``."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any

from segdata_etl import catlin_frames as frames
from segdata_etl.common.copy_plan import read_full
from segdata_etl.common.ingested import IngestedDataset
from segdata_etl.datasets import external

DATASET = "catlin_seaview"
CITATION = (
    "Seaview Survey Photo-quadrat and Image Classification Dataset (Gonzalez-Rivero et al., 2019)"
)
LICENSE = "CC BY-NC-SA 4.0"


def add_build_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared external-build options; Catlin needs no others."""
    external.add_build_arguments(parser)


def _select_frames(
    client: Any, ingested: IngestedDataset, images: list[external.IngestedImage], workers: int
) -> list[external.IngestedImage]:
    """Substitute only the reviewed crops before dropping out-of-bounds points."""
    crops = [im for im in images if im.group == frames.REGION and im.image_id in frames.SHA256]
    if not crops:
        return images
    if missing := frames.SHA256.keys() - {im.image_id for im in crops}:
        raise ValueError(f"Reviewed Catlin crops missing from the ingest: {sorted(missing)}")
    original = external.probe_ingested_images(client, crops, ingested=ingested, workers=workers)
    annotations = ingested.annotations
    selected = annotations[annotations["image_id"].isin(frames.SHA256)]
    outside = ~selected["row"].between(0, 1030) | ~selected["col"].between(0, 1030)
    if outside.any():
        raise ValueError(
            f"Points outside Catlin photo-quadrat: {selected.loc[outside, 'image_id'].unique()}"
        )

    def reviewed(im: external.IngestedImage) -> external.IngestedImage:
        row = original.rows[im.image_id]
        if (row["width"], row["height"]) != (994, 994):
            raise ValueError(f"{im.image_id}: expected a 994x994 annotated crop")
        key = frames.photo_key(im.image_id)
        if key not in ingested.objects:
            raise ValueError(f"Missing Catlin photo-quadrat {key}")
        obj = ingested.objects[key]
        data = read_full(client, ingested.bucket, ingested.prefix + key, f'"{obj.etag}"')
        frames.check_photo(im.image_id, data)
        return replace(
            im,
            key=key,
            etag=obj.etag,
            attrs={
                "frame": "photo_quadrats",
                "survey": "37035",
                "sha256": frames.SHA256[im.image_id],
            },
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        replacements = {im.image_id: im for im in pool.map(reviewed, crops)}
    return [
        replacements[im.image_id]
        if im.group == frames.REGION and im.image_id in frames.SHA256
        else im
        for im in images
    ]


def build(args: argparse.Namespace, client: Any) -> int:
    """Stage a ``catlin_seaview`` version, one group per region.

    Returns:
        0 once the version is staged.
    """
    return external.build_point_dataset(
        args,
        client,
        dataset=DATASET,
        citation=CITATION,
        source_license=LICENSE,
        annotated_ids=lambda annotations: zip(
            annotations["region"], annotations["image_id"], strict=True
        ),
        what="catlin images",
        select_frames=_select_frames,
    )
