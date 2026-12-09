"""The CoralNet dataset tables of a frozen build run, one group ``s<id>`` per source.

A build run's kept images are listed at their source, probed (HEAD, plus a full read for a
multipart or CRC-less object) for the values their server-side copy will carry, and turned into
``images.parquet``, ``points.parquet`` and ``labels.parquet`` rows.
"""

from __future__ import annotations

import io
import json
import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from coralnet_scraper.s3_io import (
    images_prefix,
    object_key_image_list_csv,
    read_csv_s3,
)
from segdata_etl.common.copy_plan import (
    ImageHeader,
    ImageOutcome,
    ObjectFacts,
    needs_full_read,
    read_full,
    read_image_header,
)
from segdata_etl.common.jpeg_header import STATUSES_WITH_DIMENSIONS
from segdata_etl.common.points import drop_points_outside
from segdata_etl.common.s3_objects import (
    EXTENSIONS,
    head_with_checksum,
    md5_hex,
    sniff_media_type,
)
from segdata_etl.datasets.coralnet.known_exclusions import group_of
from segdata_spec.layout import image_prefix
from segdata_spec.s3 import crc64nvme_b64, get_bytes, norm_etag
from segdata_spec.schema import (
    IMAGES_SCHEMA,
    LABELS_SCHEMA,
    POINTS_SCHEMA,
)

from .annotations import _IMAGE_LIST_NAME, derive_image_id
from .config import DEFAULT_OUTPUT_S3_PREFIX
from .io import CsvReader
from .markers import MarkerInfo, skipped_mask

logger = logging.getLogger(__name__)

FAMILY = "coralnet"
IMAGE_PREFIX = image_prefix(FAMILY)
SOURCE_TYPE = "coralnet-scrape"
ANNOTATOR = "default"
# CoralNet label 2474 is named the literal string "None", which pandas read as NaN into id2name.
_NONE_NAMED_LABEL = "2474"
# Probes per batch, the unit of progress logging.
_PROBE_BATCH = 1000
# Bytes read to recognise a PNG signature, the longer of the two supported magic numbers.
_SNIFF_BYTES = 8
_SOURCE_MISSING = "source_missing"
_SKIPPED = "skipped_by_scraper"
_NOT_FOUND = "not_found"
_UNSUPPORTED = "unsupported_format"
_NO_DIMENSIONS = "no_dimensions"
# The reason the external ingests count a point outside its image under.
_OUT_OF_BOUNDS = "points_out_of_bounds"
# Images, every point of which was out of bounds.
_ALL_OUT_OF_BOUNDS = "all_points_out_of_bounds"
# width and height are set only for an image whose header the probe read.
_OBJECT_COLUMNS = [
    "image_id",
    "key",
    "media_type",
    "etag",
    "size",
    "crc64nvme",
    "source_fingerprint",
    "width",
    "height",
]


@dataclass(frozen=True)
class BuildTables:
    """A CoralNet build run's annotations and images frames and its id2name map."""

    annotations: pd.DataFrame
    images: pd.DataFrame
    id2name: dict[str, Any]


def labels_table(id2name: dict[str, Any]) -> pa.Table:
    """One identity-mapped label row per id2name entry, sorted by id."""
    rows = [
        {
            "label_id": int(label_id),
            "name": "None" if label_id == _NONE_NAMED_LABEL else value,
            "mermaid_benthic_attribute_id": None,
            "mermaid_benthic_attribute": None,
            "mermaid_growth_form": None,
            "mapping_source": "identity",
        }
        for label_id, value in sorted(id2name.items(), key=lambda item: int(item[0]))
    ]
    return pa.Table.from_pylist(rows, schema=LABELS_SCHEMA)


def _select_images(
    build: BuildTables, skipped: Mapping[int, frozenset[str]]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Return the annotated images with dimensions, their annotations and the dropped counts.

    An image with no dimensions is dropped with its points: counted as ``skipped_by_scraper`` when
    the build reads it as ``not_found`` and its source's marker lists it in ``skipped``; else as
    ``no_dimensions``.
    """
    images, annotations = build.images, build.annotations
    status = images["header_status"].astype(str)
    has_dims = status.isin(STATUSES_WITH_DIMENSIONS)
    keys = ["source_id", "image_id"]
    listed = annotations.merge(images[keys], on=keys, how="left", indicator=True)
    with_image = (listed["_merge"] == "both").to_numpy()
    with_dims = images[has_dims]
    kept = with_dims[with_dims["image_id"].isin(annotations["image_id"][with_image])]
    skip = ~has_dims & (status == _NOT_FOUND) & skipped_mask(images, skipped)
    points = annotations[annotations["image_id"].isin(kept["image_id"]) & with_image]
    dropped = {
        _NO_DIMENSIONS: int((~has_dims & ~skip).sum()),
        _SKIPPED: int(skip.sum()),
        "no_annotations": len(with_dims) - len(kept),
        "annotations_without_image": int((~with_image).sum()),
    }
    return kept, points, dropped


def _source_names(image_list: pd.DataFrame, source_id: int) -> pd.DataFrame:
    """Map image_id to the image_list Name without its status suffix, as the build derives it.

    Raises:
        ValueError: An Image Page has no image id, or one image_id carries two different names.
    """
    image_ids = derive_image_id(image_list["Image Page"])
    if image_ids.isna().any():
        bad = image_list["Image Page"][image_ids.isna()].tolist()
        raise ValueError(f"source {source_id}: image_list has unparseable Image Page {bad[:10]}")
    names = pd.DataFrame(
        {
            "image_id": image_ids,
            "source_name": image_list["Name"].astype(str).str.extract(_IMAGE_LIST_NAME)["stripped"],
        }
    )
    names = names.drop_duplicates()
    repeated = names["image_id"][names["image_id"].duplicated()]
    if not repeated.empty:
        raise ValueError(f"image_list names image ids twice: {sorted(set(repeated))[:10]}")
    return names


def _attach_sources(
    kept: pd.DataFrame, fingerprints: dict[str, str], names: pd.DataFrame
) -> tuple[pd.DataFrame, list[str]]:
    """Add each image's unquoted source ETag and name; return the rows and the ids with no source."""
    rows = kept.assign(source_fingerprint=kept["s3_key"].map(fingerprints))
    missing = rows["source_fingerprint"].isna()
    rows = rows[~missing].merge(names, on="image_id", how="left")
    rows["source_fingerprint"] = rows["source_fingerprint"].map(norm_etag)
    return rows, sorted(kept["image_id"][missing].tolist())


def _image_key(source_id: int, image_id: str, media_type: str, suffix: str | None = None) -> str:
    """Return ``s<source_id>/<image_id>.<ext>``, or ``s<source_id>/<image_id>~<suffix>.<ext>``."""
    stem = image_id if suffix is None else f"{image_id}~{suffix}"
    return f"{group_of(source_id)}/{stem}.{EXTENSIONS[media_type]}"


def _images_table(rows: pd.DataFrame) -> pa.Table:
    frame = pd.DataFrame(
        {
            "image_id": rows["image_id"].astype(str),
            "key": rows["key"],
            "etag": rows["etag"],
            "size": rows["size"].astype("int64"),
            "crc64nvme": rows["crc64nvme"].where(rows["crc64nvme"].notna(), None),
            "media_type": rows["media_type"],
            "width": rows["width"].astype("int32"),
            "height": rows["height"].astype("int32"),
            "group": rows["source_id"].map(group_of),
            "mask_key": None,
            "mask_etag": None,
            "mask_size": None,
            "mask_crc64nvme": None,
            "source_fingerprint": rows["source_fingerprint"],
            "source_name": rows["source_name"].where(rows["source_name"].notna(), None),
            "attrs": [
                json.dumps({"source_id": int(sid), "source_key": key})
                for sid, key in zip(rows["source_id"], rows["s3_key"], strict=True)
            ],
        }
    ).sort_values("image_id", kind="mergesort")
    return pa.Table.from_pandas(frame, schema=IMAGES_SCHEMA, preserve_index=False)


def _points_table(points: pd.DataFrame) -> pa.Table:
    frame = pd.DataFrame(
        {
            "image_id": points["image_id"].astype(str),
            "row": points["row"],
            "col": points["col"],
            "label_id": points["coralnet_id"],
            "annotator": ANNOTATOR,
        }
    ).sort_values(["image_id", "row", "col"], kind="mergesort")
    return pa.Table.from_pandas(frame, schema=POINTS_SCHEMA, preserve_index=False)


def _string_csv_reader(client: Any) -> CsvReader:
    """A boto3 reader yielding every cell as a string, as the DuckDB ``all_varchar`` reader does."""

    def _reader(bucket: str, key: str) -> pd.DataFrame | None:
        return read_csv_s3(client, bucket, key, dtype=str, keep_default_na=False, index_col=False)

    return _reader


def _read_source(
    client: Any, reader: CsvReader, bucket: str, prefix: str, source_id: int
) -> tuple[dict[str, str], pd.DataFrame]:
    """Return the ``{key: ETag}`` listing of the source's ``images/`` and its image_list names.

    Raises:
        RuntimeError: The source has no image_list.csv.
    """
    image_list = reader(bucket, object_key_image_list_csv(prefix, source_id))
    if image_list is None:
        raise RuntimeError(f"source {source_id}: image_list.csv is missing")
    etags: dict[str, str] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=images_prefix(prefix, source_id)):
        etags.update({entry["Key"]: entry["ETag"] for entry in page.get("Contents", [])})
    return etags, _source_names(image_list, source_id)


def _gather_sources(
    client: Any, bucket: str, prefix: str, source_ids: Sequence[int]
) -> tuple[dict[str, str], pd.DataFrame]:
    """Return the merged ``{key: ETag}`` listings and names of ``source_ids``, read in turn."""
    reader = _string_csv_reader(client)
    results = [_read_source(client, reader, bucket, prefix, sid) for sid in source_ids]
    etags = {key: etag for listing, _names in results for key, etag in listing.items()}
    empty = pd.DataFrame({"image_id": pd.Series(dtype=str), "source_name": []})
    names = pd.concat([empty, *(names for _listing, names in results)], ignore_index=True)
    return etags, names


def _count_unnamed(rows: pd.DataFrame) -> int:
    """Count the rows with no source name, logging their image ids."""
    absent = rows["source_name"].isna()
    if absent.any():
        logger.warning(
            "%d images are absent from their image_list.csv; source names stay null for ids: %s",
            int(absent.sum()),
            sorted(rows["image_id"][absent].astype(str).tolist()),
        )
    return int(absent.sum())


def _object_row(
    source_id: int,
    image_id: str,
    facts: ObjectFacts,
    media_type: str,
    header: ImageHeader | None = None,
) -> dict[str, Any]:
    return {
        "width": None if header is None else header.width,
        "height": None if header is None else header.height,
        "image_id": image_id,
        "key": _image_key(source_id, image_id, media_type),
        "media_type": media_type,
        "etag": facts.etag,
        "size": facts.size,
        "crc64nvme": facts.crc64nvme,
        "source_fingerprint": facts.source_etag,
    }


def _media_type(
    client: Any, bucket: str, key: str, header_status: str, head: Mapping[str, Any]
) -> str | None:
    """JPEG for a header the JPEG parser read; otherwise sniffed from the first bytes.

    None when the sniffed bytes are neither JPEG nor PNG.
    """
    if header_status == "ok":
        return "image/jpeg"
    if head["ContentLength"] == 0:
        return None  # S3 answers a ranged GET on an empty object with 416
    response = client.get_object(Bucket=bucket, Key=key, Range=f"bytes=0-{_SNIFF_BYTES - 1}")
    return sniff_media_type(response["Body"].read())


def _object_facts(client: Any, bucket: str, key: str, head: Mapping[str, Any]) -> ObjectFacts:
    """The values the copy will carry: the HEAD's, or a whole read's for a multipart or CRC-less object.

    The whole read needs no parseable image header; width and height come from the build run,
    or from the header ``_probe_one`` reads.
    """
    source_etag = norm_etag(head["ETag"])
    if needs_full_read(head):
        data = read_full(client, bucket, key, head["ETag"])
        return ObjectFacts(md5_hex(data), len(data), crc64nvme_b64(data), source_etag)
    return ObjectFacts(source_etag, head["ContentLength"], head["ChecksumCRC64NVME"], source_etag)


def _probe_one(client: Any, bucket: str, image: Mapping[str, Any]) -> ImageOutcome:
    """Probe one original; a drop is ``source_missing``, ``unsupported_format`` or ``no_dimensions``.

    An image with no build width, or whose size changed since the build, has its header read from
    the HEAD's object version, for its media type, width and height; an unreadable header is
    ``no_dimensions``.
    """
    image_id, key = str(image["image_id"]), str(image["s3_key"])
    head = head_with_checksum(client, bucket, key)
    if head is None:
        return ImageOutcome(image_id, dropped=_SOURCE_MISSING)
    header = None
    if pd.isna(image["width"]) or image["file_size"] != head["ContentLength"]:
        header = read_image_header(client, bucket, key, head["ETag"], head["ContentLength"])
        if header is None:
            return ImageOutcome(image_id, dropped=_NO_DIMENSIONS)
        media_type: str | None = header.media_type
    else:
        media_type = _media_type(client, bucket, key, str(image["header_status"]), head)
    if media_type is None:
        return ImageOutcome(image_id, dropped=_UNSUPPORTED)
    facts = _object_facts(client, bucket, key, head)
    row = _object_row(int(image["source_id"]), image_id, facts, media_type, header)
    return ImageOutcome(image_id, row=row)


def _kept_frame(outcomes: Sequence[ImageOutcome]) -> pd.DataFrame:
    rows = [{c: o.row[c] for c in _OBJECT_COLUMNS} for o in outcomes if o.row is not None]
    return pd.DataFrame(rows, columns=_OBJECT_COLUMNS)


def _probe_pending(
    client: Any, bucket: str, pending: pd.DataFrame, *, workers: int
) -> list[ImageOutcome]:
    """Probe ``pending`` in batches on ``workers`` threads; return every outcome."""
    columns = ["image_id", "source_id", "s3_key", "header_status", "width", "file_size"]
    images = pending[columns].to_dict("records")
    outcomes: list[ImageOutcome] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(images), _PROBE_BATCH):
            batch = images[start : start + _PROBE_BATCH]
            outcomes += pool.map(lambda image: _probe_one(client, bucket, image), batch)
            logger.info("probed %d of %d images", start + len(batch), len(images))
    return outcomes


def _record_drops(outcomes: Sequence[ImageOutcome], dropped: dict[str, int]) -> None:
    """Add the probe's drops to ``dropped`` by reason, logging the image ids of each reason."""
    reasons = Counter(o.dropped for o in outcomes if o.dropped is not None)
    for reason in (_SOURCE_MISSING, _UNSUPPORTED, _NO_DIMENSIONS):
        ids = sorted(o.image_id for o in outcomes if o.dropped == reason)
        if ids:
            logger.warning("%d images dropped as %s: %s", len(ids), reason, ids)
        dropped[reason] = dropped.get(reason, 0) + reasons[reason]


def _with_objects(rows: pd.DataFrame, objects: pd.DataFrame) -> pd.DataFrame:
    """Join each row to its object fields by image id; rows without them are dropped.

    A width and height the probe read replace the row's.
    """
    keyed = rows.drop(columns=["source_fingerprint"]).assign(_id=rows["image_id"].astype(str))
    found = objects.drop(columns=["image_id"]).assign(_id=objects["image_id"].astype(str))
    joined = keyed.merge(found, on="_id", how="inner", suffixes=("", "_read"))
    for column in ("width", "height"):
        read = joined.pop(f"{column}_read")
        joined[column] = read.where(read.notna(), joined[column])
    return joined.drop(columns=["_id"])


def _build_key(build_run: str, kind: str, suffix: str) -> str:
    return f"{DEFAULT_OUTPUT_S3_PREFIX}/{build_run}/coralnet_{kind}_{build_run}.{suffix}"


def read_build(
    client: Any, bucket: str, build_run: str, source_ids: Sequence[int] | None = None
) -> BuildTables:
    """Read a build run's tables, keeping only ``source_ids`` when given.

    id2name is read as JSON so string names stay strings.
    """
    frames = {
        kind: pq.read_table(
            io.BytesIO(get_bytes(client, bucket, _build_key(build_run, kind, "parquet")))
        ).to_pandas()
        for kind in ("annotations", "images")
    }
    id2name = json.loads(get_bytes(client, bucket, _build_key(build_run, "id2name", "json")))
    if source_ids is not None:
        frames = {k: f[f["source_id"].isin(source_ids)] for k, f in frames.items()}
    return BuildTables(annotations=frames["annotations"], images=frames["images"], id2name=id2name)


def _source_key(row: Mapping[str, Any]) -> str:
    source_key: str = json.loads(row["attrs"])["source_key"]
    return source_key


def _record_missing(missing: Sequence[str], dropped: dict[str, int]) -> None:
    """Count the images the listing lacks as ``source_missing``, logging their ids."""
    if missing:
        logger.warning(
            "%d source originals are missing; dropped image ids: %s", len(missing), missing
        )
    dropped[_SOURCE_MISSING] = len(missing)


def _drop_points_outside_images(
    points: pa.Table, images: pa.Table, dropped: dict[str, int]
) -> tuple[pa.Table, pa.Table]:
    """Drop the points outside their image's final size, then the images left with no point.

    ``images`` holds every row of the part, probed and reused, at its final width and height.
    Returns the kept points, in order, and the kept images. The points are counted in
    ``dropped`` as ``points_out_of_bounds``, the images as ``all_points_out_of_bounds``.
    """
    kept, by_group, emptied = drop_points_outside(points, images)
    dropped[_OUT_OF_BOUNDS] = sum(by_group.values())
    dropped[_ALL_OUT_OF_BOUNDS] = len(emptied)
    in_bounds = pc.invert(
        pc.is_in(images.column("image_id"), pa.array(sorted(emptied), pa.string()))
    )
    return kept, images.filter(in_bounds)


def _revisions(markers: Mapping[int, MarkerInfo], source_ids: Sequence[int]) -> dict[int, str]:
    """Map each source id to its marker's ``completed_at``.

    Raises:
        RuntimeError: A source has no marker, or its marker has no ``completed_at``.
    """
    revisions = {
        sid: completed
        for sid in source_ids
        if sid in markers and (completed := markers[sid].completed_at) is not None
    }
    lacking = [sid for sid in source_ids if sid not in revisions]
    if lacking:
        named = ", ".join(group_of(sid) for sid in lacking)
        raise RuntimeError(f"sources {named} have no completion marker with a completed_at")
    return revisions
