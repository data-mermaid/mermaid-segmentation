"""Moorea Labeled Corals ingestion: validate a manually downloaded tree and publish to S3.

The EDI ``knb-lter-mcr.5006`` package requires authentication, so nothing is downloaded.
Raw layout (``--data-dir``)::

    <root>/<year>/<image>.<jpg|jpeg|png|tif|tiff>
    <root>/<year>/<image>.<ext>.txt      # one "row;col;label" line per point
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ..common.images import find_undecodable
from ..common.labels import build_classes_and_colors, canonicalize
from ..common.manifest import IngestSource, RawIngestSpec, raw_manifest
from ..common.release import (
    RawBuild,
    S3Target,
    plan_uploads,
    preflight,
    put_raw_release,
    upload_batches,
)

logger = logging.getLogger(__name__)

DATASET_NAME = "moorea_labeled_corals"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
# Points labelled OFF (any case) fell outside the annotatable region of the photo.
_OFF_LABEL_TOKEN = "off"

_COLUMNS = ["year", "image_id", "image_ext", "row", "col", "source_label_name", "raw_label_name"]
_SORT_KEYS = ["year", "image_id", "row", "col"]
PARQUET_COLUMNS = {
    "year": "Survey year (string), the name of the raw year directory.",
    "image_id": "Image filename stem, without the extension.",
    "image_ext": "Image filename extension including the dot (e.g. '.jpg').",
    "row": "Annotation pixel row (y, integer).",
    "col": "Annotation pixel column (x, integer).",
    "source_label_name": "Case-merged label name (matches keys in classes.json).",
    "raw_label_name": "Label exactly as spelled in the raw annotation file.",
}

SOURCE = IngestSource(
    citation="Beijbom et al., 'Automated Annotation of Coral Reef Survey Images', IEEE CVPR, 2012.",
    raw_data_url="https://portal.edirepository.org/nis/mapbrowse?scope=knb-lter-mcr&identifier=5006",
    license="CC BY 4.0",
)

_Pair = tuple[str, Path, Path]
# (year, image path, parsed ``(row, col, label)`` points) of one decodable image.
_ParsedImage = tuple[str, Path, list[tuple[int, int, str]]]


@dataclass(frozen=True)
class RawTree:
    """The decodable images with their parsed points, and the ``<year>/<filename>`` of the rest."""

    images: list[_ParsedImage]
    damaged: list[str]


def add_arguments(parser: argparse.ArgumentParser, *, workdir: Path) -> None:
    """Register the Moorea Labeled Corals flags; ``workdir`` is unused (manual download)."""
    del workdir
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Unzipped EDI knb-lter-mcr.5006 package, laid out as <year>/<image> + <image>.txt.",
    )


def collect_pairs(raw_root: Path) -> list[_Pair]:
    """Return ``(year, image_path, annotation_path)`` for every image under ``raw_root``."""
    pairs: list[_Pair] = []
    for year_dir in sorted(d for d in raw_root.iterdir() if d.is_dir() and d.name.isdigit()):
        for image_path in sorted(year_dir.iterdir()):
            if not image_path.is_file() or image_path.suffix.lower() not in IMG_EXTS:
                continue
            ann_path = image_path.with_name(image_path.name + ".txt")
            if not ann_path.exists():
                raise FileNotFoundError(f"Missing annotation file for image: {image_path}")
            pairs.append((year_dir.name, image_path, ann_path))
    if not pairs:
        raise FileNotFoundError(f"No <year>/<image> pairs under {raw_root}")
    return pairs


def parse_annotations(txt_path: Path) -> list[tuple[int, int, str]]:
    """Parse a ``row;col;label`` file, skipping ``#`` comments."""
    rows: list[tuple[int, int, str]] = []
    for number, line in enumerate(txt_path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip().startswith("#"):
            continue
        fields = [p.strip() for p in line.split(";")]
        try:
            row, col, label = fields
            rows.append((int(row), int(col), label))
        except ValueError as e:
            raise ValueError(f"{txt_path}:{number}: expected 'row;col;label', got {line!r}") from e
    return rows


def _find_damaged(pairs: list[_Pair], *, workers: int) -> tuple[list[_Pair], list[str]]:
    """Split ``pairs`` into decodable pairs and ``<year>/<filename>`` names of the rest."""
    bad = {path for path, _ in find_undecodable([p[1] for p in pairs], workers=workers)}
    valid = [p for p in pairs if p[1] not in bad]
    damaged = [f"{year}/{path.name}" for year, path, _ in pairs if path in bad]
    return valid, damaged


def _build_annotations(
    images: list[_ParsedImage],
) -> tuple[pd.DataFrame, dict[str, str], int]:
    """Return the annotations frame, the raw-to-canonical label map, and the OFF-point count."""
    raw_rows: list[tuple[str, str, str, int, int, str]] = []
    n_off = 0
    for year, image_path, points in images:
        for row, col, label in points:
            if label.lower() == _OFF_LABEL_TOKEN:
                n_off += 1
                continue
            raw_rows.append((year, image_path.stem, image_path.suffix, row, col, label))
    df = pd.DataFrame(
        raw_rows, columns=["year", "image_id", "image_ext", "row", "col", "raw_label_name"]
    )
    df = df.astype({"row": "int64", "col": "int64"})
    raw_to_canonical = canonicalize(set(df["raw_label_name"]))
    df["source_label_name"] = df["raw_label_name"].map(raw_to_canonical)
    return df[_COLUMNS], raw_to_canonical, n_off


def read(data_dir: Path, workers: int) -> RawTree:
    """Pair each image with its annotation file, drop the undecodable ones, parse the rest."""
    pairs = collect_pairs(data_dir)
    valid, damaged = _find_damaged(pairs, workers=workers)
    for name in damaged:
        logger.warning("Dropping damaged image %s and its annotations", name)
    return RawTree([(year, path, parse_annotations(ann)) for year, path, ann in valid], damaged)


def build(raw: RawTree) -> RawBuild:
    """Build the annotations, classes, colours and image uploads of ``raw``."""
    annotations, raw_to_canonical, n_off = _build_annotations(raw.images)
    merges = {name: canon for name, canon in raw_to_canonical.items() if name != canon}
    classes, colors = build_classes_and_colors(annotations["source_label_name"])
    return RawBuild(
        annotations=annotations,
        classes=classes,
        colors=colors,
        uploads={"images": [(path, f"images/{year}/{path.name}") for year, path, _ in raw.images]},
        dropped={"damaged_images": len(raw.damaged), "off_annotations": n_off},
        details_inputs={"damaged_images": raw.damaged, "case_merged_labels": merges},
    )


def details(build: RawBuild, uploaded: dict[str, int], prefix: str) -> dict[str, Any]:
    """Return the damaged images and the case-merged labels."""
    del uploaded, prefix
    return build.details_inputs


SPEC = RawIngestSpec(
    name=DATASET_NAME,
    source=SOURCE,
    parquet_columns=PARQUET_COLUMNS,
    sort_keys=_SORT_KEYS,
    image_key_template="images/{year}/{image_id}{image_ext}",
    read=read,
    build=build,
    details=details,
)


def run(args: argparse.Namespace, client: Any) -> int:
    """Ingest Moorea Labeled Corals into S3; return the process exit code."""
    target = S3Target(args.bucket, args.prefix.strip("/"), args.dry_run)
    preflight(client, target, DATASET_NAME, overwrite=args.overwrite)
    data_dir = args.data_dir.expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"--data-dir does not exist: {data_dir}")

    built = build(read(data_dir, args.workers))
    batches = plan_uploads(
        built,
        target.prefix,
        skip_existing=args.skip_existing_s3,
        overwrite=args.overwrite,
        refreshed_on_overwrite=SPEC.refreshed_on_overwrite,
    )
    uploaded = upload_batches(client, target, batches, workers=args.workers)
    put_raw_release(
        client,
        target,
        dataset_name=DATASET_NAME,
        annotations=built.annotations,
        sort_by=_SORT_KEYS,
        classes=built.classes,
        colors=built.colors,
        manifest=raw_manifest(SPEC, built, target, uploaded),
        overwrite=args.overwrite,
    )
    return 0
