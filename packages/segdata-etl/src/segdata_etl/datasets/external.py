"""Shared steps of the external datasets (Catlin, Moorea, Pacific, Benthos).

Each reads its ingest ``external_validation_datasets/<name>/`` prefix, and these helpers build the
uniform tables from it: labels, points, and the ``images.parquet`` rows of the probed images.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from segdata_etl.common.copy_plan import (
    ImageHeader,
    ImageOutcome,
    ObjectFacts,
    StagedFile,
    probe_image,
    stage_bytes,
)
from segdata_etl.common.ingested import (
    IngestedDataset,
    IngestedObject,
    read_ingested,
    source_info,
)
from segdata_etl.common.labels import (
    load_taxonomy,
    resolve_taxonomy_name,
    taxonomy_name_index,
    taxonomy_pin_from_args,
)
from segdata_etl.common.s3_objects import (
    EXTENSIONS,
    SourceChanged,
    head_with_checksum,
    md5_hex,
)
from segdata_etl.label_maps.curated import load_curated
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import Publishable, publishable_repo
from segdata_spec.layout import image_prefix
from segdata_spec.manifest import SourceInfo
from segdata_spec.read import Taxonomy
from segdata_spec.s3 import crc64nvme_b64, norm_etag
from segdata_spec.schema import (
    LABELS_SCHEMA,
    POINTS_SCHEMA,
)

logger = logging.getLogger(__name__)

_IMAGES_FOLDER = "images"
_PNG = "image/png"


Identify = Callable[[str], tuple[str, str] | None]


@dataclass(frozen=True)
class IngestedImage:
    """One ingested image object: ``key`` is relative to the ingest prefix, ``etag`` unquoted.

    ``mask_key`` is the ingested key of the image's PNG mask, relative to the same prefix;
    ``attrs`` holds dataset-specific extras written to ``images.parquet`` as JSON.
    """

    image_id: str
    group: str
    key: str
    etag: str
    mask_key: str | None = None
    attrs: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class IngestedProbe:
    """What probing the ingested images found.

    ``images`` holds the readable images in input order; ``rows`` their ``images.parquet`` rows by
    image id; ``sniffed`` maps each ingested key to its ``ImageHeader``; ``unreadable`` the
    ids of the images whose header could not be read.
    """

    images: list[IngestedImage]
    rows: dict[str, dict[str, Any]]
    sniffed: dict[str, ImageHeader]
    unreadable: list[str]


def build_labels(classes: Mapping[str, int], curated: pa.Table, attributes: pa.Table) -> pa.Table:
    """Build ``labels.parquet`` from ``classes.json``, the curated map and taxonomy attributes.

    Classes join the curated map on lowercase ``name``. Label 0 (``unlabeled``) is left out. A
    curated target found in the taxonomy, ignoring case, takes its canonical name and id; one not
    found keeps the curated value with a null id.

    Raises:
        ValueError: A class has no row in the curated map.
        AmbiguousTaxonomyName: A curated target matches more than one taxonomy name, ignoring case.
    """
    index = taxonomy_name_index(attributes)
    targets = {row["name"].lower(): row["mermaid_benthic_attribute"] for row in curated.to_pylist()}
    rows = []
    for name, label_id in sorted(classes.items(), key=lambda item: item[1]):
        if label_id == 0:
            continue
        if name.lower() not in targets:
            raise ValueError(f"the curated map has no row for class {name!r} (label {label_id})")
        target = targets[name.lower()]
        match = resolve_taxonomy_name(target, index) if target is not None else None
        rows.append(
            {
                "label_id": label_id,
                "name": name,
                "mermaid_benthic_attribute_id": match[0] if match else None,
                "mermaid_benthic_attribute": match[1] if match else target,
                "mermaid_growth_form": None,
                "mapping_source": "curated",
            }
        )
    return pa.Table.from_pylist(rows, schema=LABELS_SCHEMA)


def build_points(annotations: pd.DataFrame, classes: Mapping[str, int]) -> pa.Table:
    """Build ``points.parquet`` from ``image_id, row, col, source_label_name, annotator`` rows.

    Raises:
        ValueError: A ``source_label_name`` is not in ``classes.json``.
    """
    unknown = sorted(set(annotations["source_label_name"]) - set(classes))
    if unknown:
        raise ValueError(f"label names not in classes.json: {unknown}")
    return pa.table(
        {
            "image_id": annotations["image_id"].astype(str).tolist(),
            "row": annotations["row"].tolist(),
            "col": annotations["col"].tolist(),
            "label_id": annotations["source_label_name"].map(classes).tolist(),
            "annotator": annotations["annotator"].astype(str).tolist(),
        }
    ).cast(POINTS_SCHEMA)


def group_folder_identity(key: str) -> tuple[str, str] | None:
    """Identify ``images/<group>/<image_id>.<ext>`` as ``(image_id, group)``; None off ``images/``.

    Raises:
        ValueError: A key under ``images/`` is not exactly one folder deep.
    """
    parts = PurePosixPath(key).parts
    if parts[0] != _IMAGES_FOLDER:
        return None
    if len(parts) != 3:
        raise ValueError(f"ingested image {key!r} is not at images/<group>/<file>")
    return PurePosixPath(parts[2]).stem, parts[1]


def ingested_images(
    objects: Mapping[str, IngestedObject], identify: Identify
) -> list[IngestedImage]:
    """Return the objects ``identify`` names as ``(image_id, group)``, sorted by key.

    ``identify`` takes a key relative to the ingest prefix and returns None to skip it.

    Raises:
        ValueError: Two objects share an image id.
    """
    images: dict[str, IngestedImage] = {}
    for key in sorted(objects):
        identity = identify(key)
        if identity is None:
            continue
        image_id, group = identity
        if image_id in images:
            raise ValueError(f"image id {image_id!r} is both {images[image_id].key} and {key}")
        images[image_id] = IngestedImage(image_id, group, key, objects[key].etag)
    return list(images.values())


def require_known_labels(points: pa.Table, labels: pa.Table) -> None:
    """Refuse points whose ``label_id`` is not in ``labels``, naming the unknown ids.

    Raises:
        ValueError: A point's ``label_id`` is absent from ``labels.label_id``.
    """
    known = pc.is_in(points.column("label_id"), value_set=labels.column("label_id"))
    unknown = points.filter(pc.invert(known)).column("label_id")
    if len(unknown):
        ids = sorted(set(unknown.to_pylist()))
        raise ValueError(f"{len(unknown)} points carry label ids not in labels.parquet: {ids}")


def probe_sizes(probe: IngestedProbe) -> pa.Table:
    """Return the ``image_id``, ``group``, ``width`` and ``height`` of each readable probed image."""
    rows = [
        (
            image.image_id,
            image.group,
            probe.sniffed[image.key].width,
            probe.sniffed[image.key].height,
        )
        for image in probe.images
    ]
    return pa.table(
        {
            "image_id": pa.array([r[0] for r in rows], pa.string()),
            "group": pa.array([r[1] for r in rows], pa.string()),
            "width": pa.array([r[2] for r in rows], pa.int64()),
            "height": pa.array([r[3] for r in rows], pa.int64()),
        }
    )


def drops_by_group(
    images: Iterable[IngestedImage],
    unreadable: Iterable[str],
    out_of_bounds: Mapping[str, int],
    emptied: Iterable[str],
) -> dict[str, dict[str, int]]:
    """Return each group's drop counts: ``image_unreadable_header`` for every group of ``images``.

    ``points_out_of_bounds`` joins the groups ``out_of_bounds`` names, and
    ``all_points_out_of_bounds`` the groups of the ``emptied`` image ids.
    """
    group_of = {image.image_id: image.group for image in images}
    dropped = {group: {"image_unreadable_header": 0} for group in sorted(set(group_of.values()))}
    for image_id in unreadable:
        dropped[group_of[image_id]]["image_unreadable_header"] += 1
    for group, n in out_of_bounds.items():
        dropped[group]["points_out_of_bounds"] = n
    for image_id in emptied:
        counts = dropped[group_of[image_id]]
        counts["all_points_out_of_bounds"] = counts.get("all_points_out_of_bounds", 0) + 1
    return dropped


def drop_emptied_images(probe: IngestedProbe, emptied: Collection[str]) -> IngestedProbe:
    """Return ``probe`` without the readable images whose ids are in ``emptied``."""
    return replace(
        probe,
        images=[image for image in probe.images if image.image_id not in emptied],
        rows={image_id: row for image_id, row in probe.rows.items() if image_id not in emptied},
    )


def require_same_ids(found: Collection[Any], expected: Collection[Any], *, what: str) -> None:
    """Refuse ids in only one of ``found`` and ``expected``, naming up to five of each.

    Raises:
        ValueError: The two id sets differ.
    """
    missing = sorted(set(expected) - set(found))
    extra = sorted(set(found) - set(expected))
    if missing or extra:
        raise ValueError(
            f"{what}: {len(missing)} expected but absent {missing[:5]}, "
            f"{len(extra)} present but unexpected {extra[:5]}"
        )


def image_key(image: IngestedImage, media_type: str) -> str:
    """Return ``<group>/<image_id>.<ext>``, the key relative to the image store prefix."""
    return f"{image.group}/{image.image_id}.{EXTENSIONS[media_type]}"


def _image_row(image: IngestedImage, facts: ObjectFacts, header: ImageHeader) -> dict[str, Any]:
    """Build the maskless ``images.parquet`` row of ``image``; ``attrs`` as sorted-key JSON."""
    return {
        "image_id": image.image_id,
        "key": image_key(image, header.media_type),
        "etag": facts.etag,
        "size": facts.size,
        "crc64nvme": facts.crc64nvme,
        "media_type": header.media_type,
        "width": header.width,
        "height": header.height,
        "group": image.group,
        "mask_key": None,
        "mask_etag": None,
        "mask_size": None,
        "mask_crc64nvme": None,
        "source_fingerprint": facts.source_etag,
        "source_name": PurePosixPath(image.key).name,
        "attrs": None if image.attrs is None else json.dumps(image.attrs, sort_keys=True),
    }


def _head_listed(client: Any, ingested: IngestedDataset, image: IngestedImage) -> Mapping[str, Any]:
    """HEAD the ingested image with its checksum.

    Raises:
        SourceChanged: The object is gone or its ETag differs from the listing.
    """
    key = ingested.prefix + image.key
    head = head_with_checksum(client, ingested.bucket, key)
    if head is None or norm_etag(head["ETag"]) != image.etag:
        raise SourceChanged(f"s3://{ingested.bucket}/{key} changed since it was listed")
    return head


def _probe_one(client: Any, ingested: IngestedDataset, image: IngestedImage) -> ImageOutcome:
    return probe_image(
        client,
        ingested.bucket,
        image.image_id,
        ingested.prefix + image.key,
        _head_listed(client, ingested, image),
        {},
        lambda facts, header: _image_row(image, facts, header),
    )


def probe_ingested_images(
    client: Any, images: Sequence[IngestedImage], *, ingested: IngestedDataset, workers: int
) -> IngestedProbe:
    """HEAD and sniff every ingested image on ``workers`` threads; an unreadable header drops it.

    Raises:
        SourceChanged: An image changed since the listing or while it was read.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        outcomes = list(pool.map(lambda image: _probe_one(client, ingested, image), images))
    rows = {o.image_id: o.row for o in outcomes if o.row is not None}
    kept = [image for image in images if image.image_id in rows]
    sniffed = {
        image.key: ImageHeader(
            rows[image.image_id]["media_type"],
            rows[image.image_id]["width"],
            rows[image.image_id]["height"],
        )
        for image in kept
    }
    unreadable = [o.image_id for o in outcomes if o.row is None]
    return IngestedProbe(images=kept, rows=rows, sniffed=sniffed, unreadable=unreadable)


def drop_unreadable_points(points: pa.Table, probe: IngestedProbe) -> pa.Table:
    """Return the points whose image the probe kept, in order."""
    kept = pa.array(list(probe.rows), pa.string())
    return points.filter(pc.is_in(points.column("image_id"), value_set=kept))


def _mask_columns(image: IngestedImage, mask: bytes) -> dict[str, Any]:
    """Return the ``mask_*`` columns of ``image``'s row for the mask bytes staged for it."""
    return {
        "mask_key": f"{image.group}/{image.image_id}_mask.png",
        "mask_etag": md5_hex(mask),
        "mask_size": len(mask),
        "mask_crc64nvme": crc64nvme_b64(mask),
    }


def _stage_masks(
    stage_dir: Path,
    dataset: str,
    rows: Sequence[Mapping[str, Any]],
    masks: Mapping[str, bytes],
) -> list[StagedFile]:
    """Write each row's mask bytes at its mask key; return their uploads.

    Raises:
        ObjectConflict: A staged mask file exists with other bytes.
    """
    files = []
    for row in rows:
        mask = masks[row["image_id"]]
        key = image_prefix(dataset) + row["mask_key"]
        stage_bytes(stage_dir, key, mask)
        files.append(StagedFile(key, len(mask), crc64nvme_b64(mask), _PNG))
    return files


def _suffixed_image_key(row: Mapping[str, Any], suffix: str) -> str:
    return f"{row['group']}/{row['image_id']}~{suffix}.{EXTENSIONS[row['media_type']]}"


def _suffixed_mask_key(row: Mapping[str, Any], suffix: str) -> str:
    return f"{row['group']}/{row['image_id']}~{suffix}_mask.png"


def _image_rows(probe: IngestedProbe, masks: Mapping[str, bytes] | None) -> list[dict[str, Any]]:
    """Return the kept images' rows in probe order, with mask columns when ``masks`` is given."""
    rows = [probe.rows[image.image_id] for image in probe.images]
    if masks is None:
        return rows
    return [
        {**row, **_mask_columns(image, masks[image.image_id])}
        for image, row in zip(probe.images, rows, strict=True)
    ]


@dataclass(frozen=True)
class ExternalInputs:
    """What every external ingest reads before it touches the images.

    ``curated`` is the dataset's curated label map.
    """

    repo: Publishable
    taxonomy: Taxonomy
    ingested: IngestedDataset
    source: SourceInfo
    curated: pa.Table
    labels: pa.Table


def read_external_inputs(args: argparse.Namespace, client: Any, dataset: str) -> ExternalInputs:
    """Check the tree is publishable, then read the taxonomy, ingest prefix and curated labels.

    Raises:
        FileNotFoundError: No repo root holding ``uv.lock`` is found.
        PublishRefused: The git tree is dirty or unpushed, or the pinned taxonomy is not published.
    """
    repo = publishable_repo(Path(__file__).resolve().parent)
    taxonomy = load_taxonomy(
        client, DATASET_BUCKET, taxonomy_pin_from_args(args), cache_dir=args.cache_dir
    )
    ingested = read_ingested(client, dataset, bucket=args.ingest_bucket)
    curated = load_curated(dataset, key="name")
    return ExternalInputs(
        repo=repo,
        taxonomy=taxonomy,
        ingested=ingested,
        source=source_info(ingested),
        curated=curated,
        labels=build_labels(ingested.classes, curated, taxonomy.benthic_attributes),
    )
