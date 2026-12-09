"""Catlin Seaview ingestion: read the unzipped release, drop damaged images, publish to S3.

Raw layout (``data_dir``, the tabular and per-region zips from :data:`BASE_URL`, unzipped)::

    <root>/<region>/<quadrat_id>.jpg
    <root>/tabular-data/annotations_<region>.csv
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ..common.images import find_undecodable
from ..common.labels import build_classes_and_colors, canonicalize
from ..common.manifest import IngestSource, RawIngestSpec
from ..common.release import RawBuild

logger = logging.getLogger(__name__)

DATASET_NAME = "catlin_seaview"
BASE_URL = "http://data.qld.edu.au/public/Q1281"

REGIONS: tuple[str, ...] = (
    "ATL",
    "IND_CHA",
    "IND_MDV",
    "PAC_AUS",
    "PAC_IDN_PHL",
    "PAC_SLB",
    "PAC_TLS",
    "PAC_TWN",
    "PAC_USA",
)

PARQUET_COLUMNS = {
    "region": "Catlin Seaview region code (e.g. 'ATL', 'IND_CHA').",
    "image_id": "Quadrat ID (string), filename stem of the per-region jpg.",
    "row": "Annotation pixel row (y, integer).",
    "col": "Annotation pixel column (x, integer).",
    "source_label_name": "Catlin Seaview label name (matches keys in classes.json).",
}
_REQUIRED_CSV_COLUMNS = ["quadratid", "x", "y", "label_name"]
_SORT_KEYS = ["region", "image_id", "row", "col"]

SOURCE = IngestSource(
    citation=(
        "Seaview Survey Photo-quadrat and Image Classification Dataset "
        "(Gonzalez-Rivero et al., 2019)"
    ),
    raw_data_url=BASE_URL,
    license="CC BY-NC-SA 4.0",
)


def _clean_region_csv(df: pd.DataFrame, region: str) -> pd.DataFrame:
    """Return the region's annotations as ``[region, image_id, row, col, source_label_name]``."""
    missing = [c for c in _REQUIRED_CSV_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"annotations_{region}.csv is missing required columns: {missing}")
    if df["label_name"].isna().any():
        raise ValueError(f"annotations_{region}.csv has an empty label_name")
    df["region"] = region
    df["image_id"] = df["quadratid"].astype("Int64").astype(int).astype(str)
    df["row"] = pd.to_numeric(df["y"]).round().astype(int)
    df["col"] = pd.to_numeric(df["x"]).round().astype(int)
    df["source_label_name"] = df["label_name"]
    return df[["region", "image_id", "row", "col", "source_label_name"]].reset_index(drop=True)


def build_annotations(data_root: Path) -> pd.DataFrame:
    """Read every region CSV under ``<data_root>/tabular-data`` into one annotations frame."""
    tabular_root = data_root / "tabular-data"
    if not tabular_root.is_dir():
        raise FileNotFoundError(
            f"Expected a tabular-data directory at {tabular_root}; download and unzip the "
            f"release from {BASE_URL}, then pass its root as the data_dir param."
        )
    frames = [
        _clean_region_csv(pd.read_csv(tabular_root / f"annotations_{region}.csv"), region)
        for region in REGIONS
    ]
    return pd.concat(frames, ignore_index=True)


def _find_damaged(
    annotations: pd.DataFrame, data_root: Path, *, workers: int
) -> dict[str, list[str]]:
    """Return ``{region: sorted image ids}`` whose jpg is missing or undecodable."""
    pairs = annotations[["region", "image_id"]].drop_duplicates()
    by_path = {
        data_root / region / f"{image_id}.jpg": (region, image_id)
        for region, image_id in pairs.itertuples(index=False)
    }
    damaged: dict[str, list[str]] = {region: [] for region in REGIONS}
    for path, error in find_undecodable(list(by_path), workers=workers):
        region, image_id = by_path[path]
        logger.warning("Dropping %s/%s.jpg: %s", region, image_id, error)
        damaged[region].append(image_id)
    return {region: sorted(ids) for region, ids in damaged.items()}


def _drop_damaged(annotations: pd.DataFrame, damaged: dict[str, list[str]]) -> pd.DataFrame:
    bad = {(region, image_id) for region, ids in damaged.items() for image_id in ids}
    keep = [
        (region, image_id) not in bad
        for region, image_id in zip(annotations["region"], annotations["image_id"], strict=True)
    ]
    return annotations[keep].reset_index(drop=True)


@dataclass(frozen=True)
class RawTree:
    """The raw tree's root, its annotations, and ``{region: sorted image ids}`` that are damaged."""

    data_root: Path
    annotations: pd.DataFrame
    damaged: dict[str, list[str]]


def _require_region_images(annotations: pd.DataFrame, data_root: Path) -> None:
    """Raise ``FileNotFoundError`` naming each annotated region with no jpg in its directory."""
    empty = [
        region
        for region in REGIONS
        if (annotations["region"] == region).any()
        and next((data_root / region).glob("*.jpg"), None) is None
    ]
    if empty:
        raise FileNotFoundError(
            f"No <id>.jpg under {data_root}/<region> for regions with annotations: {empty}. "
            f"Unzip each <region>.zip into data_dir so it holds <region>/<id>.jpg."
        )


def read(data_dir: Path, workers: int) -> RawTree:
    """Read every region CSV and find the images that are missing or undecodable."""
    annotations = build_annotations(data_dir)
    _require_region_images(annotations, data_dir)
    return RawTree(data_dir, annotations, _find_damaged(annotations, data_dir, workers=workers))


def build(raw: RawTree) -> RawBuild:
    """Drop the damaged images' rows, merge label case variants, and list the image uploads."""
    annotations = _drop_damaged(raw.annotations, raw.damaged)
    logger.info(
        "Dropped %d of %d annotation rows (damaged/missing images)",
        len(raw.annotations) - len(annotations),
        len(raw.annotations),
    )
    raw_to_canonical = canonicalize(set(annotations["source_label_name"]))
    annotations["source_label_name"] = annotations["source_label_name"].map(raw_to_canonical)
    merges = {name: canon for name, canon in raw_to_canonical.items() if name != canon}
    classes, colors = build_classes_and_colors(annotations["source_label_name"])
    pairs = annotations[["region", "image_id"]].drop_duplicates()
    return RawBuild(
        annotations=annotations,
        classes=classes,
        colors=colors,
        uploads={
            "images": [
                (raw.data_root / region / f"{image_id}.jpg", f"images/{region}/{image_id}.jpg")
                for region, image_id in pairs.itertuples(index=False)
            ]
        },
        dropped={"damaged_images": sum(len(ids) for ids in raw.damaged.values())},
        details_inputs={"damaged_images": raw.damaged, "case_merged_labels": merges},
    )


def details(build: RawBuild, uploaded: dict[str, int], prefix: str) -> dict[str, Any]:
    """Return the damaged images by region and the case-merged labels."""
    del uploaded, prefix
    return build.details_inputs


SPEC = RawIngestSpec(
    name=DATASET_NAME,
    source=SOURCE,
    parquet_columns=PARQUET_COLUMNS,
    sort_keys=_SORT_KEYS,
    image_key_template="images/{region}/{image_id}.jpg",
    read=read,
    build=build,
    details=details,
)
