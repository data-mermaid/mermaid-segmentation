"""``segdata pool ingest coralnet``: stage one pool part per changed CoralNet source, and the labels.

Each source of a frozen build run is group ``s<id>`` of the ``coralnet`` pool family. Its kept images
are compared with the group's latest published part, the pool index: an image whose scrape ETag
matches its pool row's source fingerprint, or that only the pool holds, reuses the pool row with no
request. Any other image is probed (HEAD, plus a full read for a multipart or CRC-less object) for
the values its server-side copy will carry. Bytes equal to the pool row's keep its key; other bytes
of a pooled image get a key suffixed with their CRC64NVME, so a published object is never replaced.
A part whose tables differ from every staged or published part of its group is staged with a
``copies.jsonl`` for its new keys; nothing is written to S3. Probed rows are checkpointed under the
stage dir so a rerun probes only the rest. The label registry extends the newest one with the
build's id2name and is staged when it changes.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import math
import os
import shlex
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from coralnet_scraper.config import get_bucket, get_prefix, validate_workers
from coralnet_scraper.s3_io import images_prefix, object_key_image_list_csv, pooled_image_ids
from segdata_etl.common.copy_plan import (
    ImageHeader,
    ImageOutcome,
    ObjectFacts,
    copy_plan,
    needs_full_read,
    read_full,
    read_image_header,
    write_copies,
)
from segdata_etl.common.jpeg_header import STATUSES_WITH_DIMENSIONS
from segdata_etl.common.s3_objects import (
    EXTENSIONS,
    head_with_checksum,
    md5_hex,
    sniff_media_type,
)
from segdata_etl.common.stage import ETL_PACKAGE
from segdata_etl.common.versions import bare_fingerprints, image_store
from segdata_etl.pool.build import fetch_pool_objects
from segdata_etl.pool.seed import _previous_labels
from segdata_etl.pool.stage import latest_ingests, stage_group_part, stage_registry
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import Publishable, publishable_repo
from segdata_spec.layout import cache_path, image_prefix, pool_part_prefix
from segdata_spec.manifest import IngestRef, SourceInfo
from segdata_spec.pool import check_registry_superset, read_part
from segdata_spec.s3 import crc64nvme_b64, get_bytes, norm_etag
from segdata_spec.schema import (
    IMAGES_SCHEMA,
    IMAGES_TABLE,
    LABELS_SCHEMA,
    POINTS_SCHEMA,
    POINTS_TABLE,
    count_labels,
)

from .annotations import _IMAGE_LIST_NAME, derive_image_id
from .config import DEFAULT_OUTPUT_S3_PREFIX, get_workers
from .io import CsvReader, make_csv_reader_s3
from .markers import MarkerInfo, read_markers, skipped_mask, skipped_of

logger = logging.getLogger(__name__)

FAMILY = "coralnet"
IMAGE_PREFIX = image_prefix(FAMILY)
SOURCE_TYPE = "coralnet-scrape"
ANNOTATOR = "default"
# Hex digits of the commit sha in a checkpoint name, as in a version name.
_SHA_LENGTH = 7
# CoralNet label 2474 is named the literal string "None", which pandas read as NaN into id2name.
_NONE_NAMED_LABEL = "2474"
# Probes per batch, the unit of progress between checkpoint writes.
_CHECKPOINT_BATCH = 1000
# Batches per checkpoint write: a crash loses at most this many batches of finished probes.
_CHECKPOINT_EVERY = 20
# Bytes read to recognise a PNG signature, the longer of the two supported magic numbers.
_SNIFF_BYTES = 8
# Hex digits of the CRC64NVME that suffix the key of a pooled image whose bytes changed.
_CRC_SUFFIX_LENGTH = 8
_SOURCE_MISSING = "source_missing"
_SKIPPED = "skipped_by_scraper"
_NOT_FOUND = "not_found"
# Header statuses of an image the scan could not read; a pooled one is kept. A corrupt image was
# read and has no size, so it is not among them.
_UNSCANNED = (_NOT_FOUND, "s3_error", "worker_exception")
_UNSUPPORTED = "unsupported_format"
_NO_DIMENSIONS = "no_dimensions"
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


def _label_name(label_id: str, value: Any) -> str:
    if label_id == _NONE_NAMED_LABEL and isinstance(value, float) and math.isnan(value):
        return "None"
    return value


def labels_table(id2name: dict[str, Any]) -> pa.Table:
    """One identity-mapped label row per id2name entry, sorted by id."""
    rows = [
        {
            "label_id": int(label_id),
            "name": _label_name(label_id, value),
            "mermaid_benthic_attribute_id": None,
            "mermaid_benthic_attribute": None,
            "mermaid_growth_form": None,
            "mapping_source": "identity",
        }
        for label_id, value in sorted(id2name.items(), key=lambda item: int(item[0]))
    ]
    return pa.Table.from_pylist(rows, schema=LABELS_SCHEMA)


def _select_images(
    build: BuildTables,
    pool_ids: Collection[str],
    skipped: Mapping[int, frozenset[str]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Return the annotated images with dimensions, their annotations and the dropped counts.

    An image the build reads as ``not_found``, ``s3_error`` or ``worker_exception`` that
    ``pool_ids`` holds is kept with no width and height: a reused pool row carries its own, and a
    probe reads them from the new bytes. A ``not_found`` image that ``pool_ids`` lacks and its
    source's marker lists in ``skipped`` is dropped with its points and counted as
    ``skipped_by_scraper``, not ``no_dimensions``.
    """
    images, annotations = build.images, build.annotations
    status = images["header_status"].astype(str)
    pooled = status.isin(_UNSCANNED) & images["image_id"].astype(str).isin(list(pool_ids))
    has_dims = status.isin(STATUSES_WITH_DIMENSIONS) | pooled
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


def _source_names(image_list: pd.DataFrame) -> pd.DataFrame:
    """Map image_id to the image_list Name without its status suffix, as the build derives it.

    Raises:
        ValueError: One image_id carries two different names.
    """
    names = pd.DataFrame(
        {
            "image_id": derive_image_id(image_list["Image Page"]),
            "source_name": image_list["Name"].astype(str).str.extract(_IMAGE_LIST_NAME)["stripped"],
        }
    ).dropna(subset=["image_id"])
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
    return f"s{source_id}/{stem}.{EXTENSIONS[media_type]}"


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
            "group": "s" + rows["source_id"].astype(str),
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


def _points_and_counts(points: pd.DataFrame) -> tuple[pa.Table, pa.Table]:
    frame = pd.DataFrame(
        {
            "image_id": points["image_id"].astype(str),
            "row": points["row"],
            "col": points["col"],
            "label_id": points["coralnet_id"],
            "annotator": ANNOTATOR,
        }
    ).sort_values(["image_id", "row", "col"], kind="mergesort")
    points_table = pa.Table.from_pandas(frame, schema=POINTS_SCHEMA, preserve_index=False)
    return points_table, count_labels(points_table)


def _list_source_etags(client: Any, bucket: str, prefix: str, source_id: int) -> dict[str, str]:
    """Return ``{key: ETag}`` of every object under the source's ``images/`` folder."""
    etags: dict[str, str] = {}
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=images_prefix(prefix, source_id)):
        etags.update({entry["Key"]: entry["ETag"] for entry in page.get("Contents", [])})
    return etags


def _string_csv_reader(client: Any) -> CsvReader:
    """A boto3 reader yielding every cell as a string, as the DuckDB ``all_varchar`` reader does."""
    return make_csv_reader_s3(client, dtype=str, keep_default_na=False, index_col=False)


def _read_source(
    client: Any, reader: CsvReader, bucket: str, prefix: str, source_id: int
) -> tuple[dict[str, str], pd.DataFrame | None]:
    """Return the source's ``{key: ETag}`` listing and its image_list names, None if unlisted."""
    image_list = reader(bucket, object_key_image_list_csv(prefix, source_id))
    if image_list is None:
        logger.warning("source %d: image_list.csv is missing; source names stay null", source_id)
        names = None
    else:
        names = _source_names(image_list)
    return _list_source_etags(client, bucket, prefix, source_id), names


def _gather_sources(
    client: Any,
    bucket: str,
    prefix: str,
    source_ids: Sequence[int],
    *,
    workers: int,
    csv_reader: CsvReader | None,
) -> tuple[dict[str, str], pd.DataFrame, list[int]]:
    """Return the merged ``{key: ETag}`` listings and names, and the sources with no image_list.

    An injected ``csv_reader`` reads the sources in turn; otherwise the worker threads read
    through the shared boto3 client, never DuckDB, whose aws extension crashes when many threads
    open connections at once.
    """
    if csv_reader is not None:
        results = [_read_source(client, csv_reader, bucket, prefix, sid) for sid in source_ids]
    else:
        reader = _string_csv_reader(client)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(
                pool.map(
                    lambda sid: _read_source(client, reader, bucket, prefix, sid),
                    source_ids,
                )
            )
    etags = {key: etag for listing, _names in results for key, etag in listing.items()}
    empty = pd.DataFrame({"image_id": pd.Series(dtype=str), "source_name": []})
    names = pd.concat(
        [empty, *(names for _listing, names in results if names is not None)], ignore_index=True
    )
    unlisted = [
        sid for sid, (_listing, names) in zip(source_ids, results, strict=True) if names is None
    ]
    return etags, names, unlisted


def _count_unnamed(rows: pd.DataFrame, unlisted: list[int]) -> int:
    """Count the rows with no source name, logging those whose source has an image_list."""
    unnamed = rows["source_name"].isna()
    absent = unnamed & ~rows["source_id"].isin(unlisted)
    if absent.any():
        logger.warning(
            "%d images are absent from their image_list.csv; source names stay null for ids: %s",
            int(absent.sum()),
            sorted(rows["image_id"][absent].astype(str).tolist()),
        )
    return int(unnamed.sum())


def _read_checkpoint(path: Path) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame({name: pd.Series(dtype=object) for name in _OBJECT_COLUMNS})
    return pd.read_parquet(path, columns=_OBJECT_COLUMNS)


def _write_checkpoint(path: Path, probed: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    latest = probed.drop_duplicates("image_id", keep="last")
    latest[_OBJECT_COLUMNS].to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _split_known(rows: pd.DataFrame, known: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the known rows matching a row's image id and source fingerprint, and the rest.

    Of two known rows for one image id, the later wins.
    """
    pairs = list(zip(rows["image_id"].astype(str), rows["source_fingerprint"], strict=True))
    held = set(zip(known["image_id"].astype(str), known["source_fingerprint"], strict=True))
    wanted = set(pairs)
    known_pairs = zip(known["image_id"].astype(str), known["source_fingerprint"], strict=True)
    # Boolean arrays, not lists: an empty list would select no columns.
    reused = known[np.array([pair in wanted for pair in known_pairs], dtype=bool)]
    pending = rows[np.array([pair not in held for pair in pairs], dtype=bool)]
    return reused.drop_duplicates("image_id", keep="last"), pending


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

    An image with no build width has its header read from the HEAD's object version, for its
    media type, width and height; an unreadable header is ``no_dimensions``.
    """
    image_id, key = str(image["image_id"]), str(image["s3_key"])
    head = head_with_checksum(client, bucket, key)
    if head is None:
        return ImageOutcome(image_id, dropped=_SOURCE_MISSING)
    header = None
    if pd.isna(image["width"]):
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
    client: Any,
    bucket: str,
    pending: pd.DataFrame,
    done: pd.DataFrame,
    *,
    workers: int,
    checkpoint: Path,
) -> list[ImageOutcome]:
    """Probe ``pending`` in batches; return every outcome.

    The checkpoint, ``done`` plus the rows kept so far, is written after every
    ``_CHECKPOINT_EVERY``-th batch and once after the last batch, never twice for one state.
    """
    columns = ["image_id", "source_id", "s3_key", "header_status", "width"]
    images = pending[columns].to_dict("records")
    outcomes: list[ImageOutcome] = []
    starts = range(0, len(images), _CHECKPOINT_BATCH)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for number, start in enumerate(starts, 1):
            batch = images[start : start + _CHECKPOINT_BATCH]
            outcomes += pool.map(lambda image: _probe_one(client, bucket, image), batch)
            if number % _CHECKPOINT_EVERY == 0 or number == len(starts):
                kept = _kept_frame(outcomes)
                _write_checkpoint(checkpoint, pd.concat([done, kept], ignore_index=True))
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


@dataclass(frozen=True)
class _PoolIndex:
    """One group's latest part, keyed by image id.

    Attributes:
        images: The part's images rows, verbatim.
        fingerprints: Each image's source fingerprint with its quotes stripped.
        objects: Each image's key, size and CRC64NVME.
    """

    images: pa.Table
    fingerprints: dict[str, str]
    objects: dict[str, tuple[str, int, str | None]]


def _pool_index(pool: pa.Table | None) -> _PoolIndex:
    """Index ``pool``, a group's latest images table; None indexes no image."""
    images = IMAGES_SCHEMA.empty_table() if pool is None else pool
    bare = bare_fingerprints(images)
    ids = [str(i) for i in images.column("image_id").to_pylist()]
    rows = images.select(["key", "size", "crc64nvme"]).to_pylist()
    return _PoolIndex(
        images=images,
        fingerprints=dict(zip(ids, bare.column("source_fingerprint").to_pylist(), strict=True)),
        objects={i: (r["key"], r["size"], r["crc64nvme"]) for i, r in zip(ids, rows, strict=True)},
    )


def _select_rows(
    client: Any,
    build: BuildTables,
    *,
    pool_ids: Collection[str],
    source_bucket: str,
    prefix: str,
    workers: int,
    csv_reader: CsvReader | None,
    skipped: Mapping[int, frozenset[str]],
) -> tuple[pd.DataFrame, list[str], pd.DataFrame, dict[str, int], list[int]]:
    """Return the listed rows, the unlisted image ids, the points, the drops and the unlisted sources.

    The listed rows carry their source fingerprint and name; the unlisted image ids are the kept
    images the scrape listing lacks, and the unlisted sources those with no image_list.
    """
    kept, points, dropped = _select_images(build, pool_ids, skipped)
    source_ids = sorted(int(sid) for sid in kept["source_id"].unique())
    etags, names, unlisted = _gather_sources(
        client, source_bucket, prefix, source_ids, workers=workers, csv_reader=csv_reader
    )
    rows, absent = _attach_sources(kept, etags, names)
    return rows, absent, points, dropped, unlisted


def _classify(
    rows: pd.DataFrame, absent: Sequence[str], fingerprints: Mapping[str, str]
) -> tuple[list[str], pd.DataFrame, list[str]]:
    """Split the images into pool rows to reuse, listed rows to probe, and ids in neither place.

    A pool row is reused when its bare source fingerprint equals the listed ETag, or when the
    listing lacks the image.
    """
    ids = rows["image_id"].astype(str)
    fps = rows["source_fingerprint"]
    matched = pd.Series(
        [fingerprints.get(i) == fp for i, fp in zip(ids, fps, strict=True)],
        index=rows.index,
        dtype=bool,
    )
    reused = sorted([*ids[matched], *(i for i in absent if i in fingerprints)])
    missing = sorted(i for i in absent if i not in fingerprints)
    return reused, rows[~matched], missing


def _stored_matches(
    client: Any,
    objects: pd.DataFrame,
    pooled: Mapping[str, tuple[str, int, str | None]],
    stored: frozenset[str],
) -> frozenset[str]:
    """Return the ids whose unsuffixed key in the image store holds the probed bytes.

    Only an id ``stored`` holds and ``pooled``, the latest part, lacks is checked, by a HEAD of its
    unsuffixed key; equal bytes are an equal size and CRC64NVME.
    """
    matches = set()
    for row in objects.to_dict("records"):
        image_id = str(row["image_id"])
        if image_id in pooled or image_id not in stored:
            continue
        head = head_with_checksum(client, DATASET_BUCKET, IMAGE_PREFIX + row["key"])
        if head is not None and (head["ContentLength"], head.get("ChecksumCRC64NVME")) == (
            row["size"],
            row["crc64nvme"],
        ):
            matches.add(image_id)
    return frozenset(matches)


def _pooled_keys(
    objects: pd.DataFrame,
    source_id: int,
    pooled: Mapping[str, tuple[str, int, str | None]],
    stored: frozenset[str],
    matches: frozenset[str],
) -> pd.DataFrame:
    """Key each probed object so that a published object is never replaced.

    Bytes equal to the row of ``pooled``, the latest part, keep its key. An image ``pooled`` lacks
    keeps its unsuffixed key when ``stored``, the image store's ids, lacks it or ``matches`` holds
    it. Any other image gets the first hex digits of its CRC64NVME as a key suffix.
    """
    keys = []
    for row in objects.to_dict("records"):
        image_id = str(row["image_id"])
        held = pooled.get(image_id)
        if held is not None and (held[1], held[2]) == (row["size"], row["crc64nvme"]):
            keys.append(held[0])
        elif held is None and (image_id not in stored or image_id in matches):
            keys.append(row["key"])
        else:
            suffix = base64.b64decode(row["crc64nvme"]).hex()[:_CRC_SUFFIX_LENGTH]
            keys.append(_image_key(source_id, image_id, row["media_type"], suffix))
    return objects.assign(key=pd.Series(keys, index=objects.index, dtype=object))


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


def checkpoint_path(stage_dir: Path, build_run: str, git_sha: str) -> Path:
    """The probe checkpoint of one build run at one commit, beside the staged bucket tree."""
    return stage_dir / "checkpoints" / f"{FAMILY}-{build_run}-{git_sha[:_SHA_LENGTH]}.parquet"


def _source_key(row: Mapping[str, Any]) -> str:
    source_key: str = json.loads(row["attrs"])["source_key"]
    return source_key


def _copies(
    images: pa.Table, source_bucket: str, pooled_keys: frozenset[str]
) -> list[dict[str, Any]]:
    """Plan the server-side copy from the scrape bucket of each image whose key the pool lacks."""
    return copy_plan(
        [row for row in images.to_pylist() if row["key"] not in pooled_keys],
        src_bucket=source_bucket,
        src_key=_source_key,
        dst_prefix=IMAGE_PREFIX,
    )


def _command_line(args: argparse.Namespace) -> str:
    parts = ["segdata", "pool", "ingest", "coralnet", "--stage-dir", str(args.stage_dir)]
    parts += ["--build-run", args.build_run]
    if args.source_ids is not None:
        parts += ["--source-ids", ",".join(str(sid) for sid in args.source_ids)]
    return shlex.join(parts)


def _workers(flag: int | None) -> int:
    return get_workers() if flag is None else validate_workers(flag)


@dataclass(frozen=True)
class _SourcePart:
    """One source's part tables, its dropped counts by reason, and the copies its new keys need."""

    images: pa.Table
    points: pa.Table
    dropped: dict[str, int]
    copies: list[dict[str, Any]]


def _probe_rows(
    client: Any,
    source_bucket: str,
    pending: pd.DataFrame,
    *,
    workers: int,
    checkpoint: Path,
    dropped: dict[str, int],
) -> pd.DataFrame:
    """Return the object rows of ``pending``, from the checkpoint or a probe; add the probe's drops."""
    done = _read_checkpoint(checkpoint)
    reused, to_probe = _split_known(pending, done)
    logger.info("%d images to probe, %d checkpointed", len(to_probe), len(pending) - len(to_probe))
    outcomes = _probe_pending(
        client, source_bucket, to_probe, done, workers=workers, checkpoint=checkpoint
    )
    _record_drops(outcomes, dropped)
    return pd.concat([reused, _kept_frame(outcomes)], ignore_index=True)


def _part_images(
    pool: _PoolIndex, reused: Sequence[str], pending: pd.DataFrame, objects: pd.DataFrame
) -> pa.Table:
    """Return the reused pool rows verbatim and the probed rows, in image_id order."""
    kept_pool = pool.images.filter(pc.is_in(pool.images["image_id"], pa.array(reused, pa.string())))
    tables = [kept_pool.select(IMAGES_SCHEMA.names).cast(IMAGES_SCHEMA)]
    probed = _with_objects(pending, objects)
    if not probed.empty:
        tables.append(_images_table(probed))
    return pa.concat_tables(tables).sort_by("image_id")


def _ingest_source(
    client: Any,
    build: BuildTables,
    source_id: int,
    *,
    pool: pa.Table | None,
    source_bucket: str,
    prefix: str,
    workers: int,
    checkpoint: Path,
    skipped: frozenset[str],
    csv_reader: CsvReader | None = None,
) -> _SourcePart:
    """Return the part of one source of ``build`` against ``pool``, its group's latest images.

    A pool row whose bare source fingerprint matches the listed ETag, or whose image the listing
    lacks, is reused with no request; an image in neither the listing nor ``pool`` is dropped as
    ``source_missing``. Every other image is probed, or read from the checkpoint.

    Raises:
        ValueError: An image_list names an image twice.
        SourceChanged: An original was replaced between its HEAD and its read.
    """
    source_build = BuildTables(
        annotations=build.annotations[build.annotations["source_id"] == source_id],
        images=build.images[build.images["source_id"] == source_id],
        id2name=build.id2name,
    )
    index = _pool_index(pool)
    rows, absent, points, dropped, unlisted = _select_rows(
        client,
        source_build,
        pool_ids=index.fingerprints.keys(),
        source_bucket=source_bucket,
        prefix=prefix,
        workers=workers,
        csv_reader=csv_reader,
        skipped={source_id: skipped},
    )
    reused, pending, missing = _classify(rows, absent, index.fingerprints)
    if missing:
        logger.warning(
            "%d source originals are missing; dropped image ids: %s", len(missing), missing
        )
    dropped[_SOURCE_MISSING] = len(missing)
    objects = _probe_rows(
        client, source_bucket, pending, workers=workers, checkpoint=checkpoint, dropped=dropped
    )
    stored = frozenset(str(i) for i in pooled_image_ids(client, source_id))
    matches = _stored_matches(client, objects, index.objects, stored)
    objects = _pooled_keys(objects, source_id, index.objects, stored, matches)
    images = _part_images(index, reused, pending, objects)
    names = images.select(["image_id", "source_name"]).to_pandas().assign(source_id=source_id)
    dropped["source_name_missing"] = _count_unnamed(names, unlisted)
    kept_points = points[points["image_id"].astype(str).isin(images["image_id"].to_pylist())]
    stored_keys = objects["key"][objects["image_id"].astype(str).isin(matches)]
    pooled_keys = frozenset([*(key for key, _, _ in index.objects.values()), *stored_keys])
    return _SourcePart(
        images=images,
        points=_points_and_counts(kept_points)[0],
        dropped=dropped,
        copies=_copies(images, source_bucket, pooled_keys),
    )


def _merge_registry(prev: pa.Table | None, id2name: dict[str, Any]) -> pa.Table:
    """Return ``prev`` with the build's names over its ids and the build's new ids, in id order.

    An id of ``prev`` that ``id2name`` lacks keeps its row; None starts from no row.
    """
    built = labels_table(id2name).to_pylist()
    names = {row["label_id"]: row["name"] for row in built}
    rows = (
        []
        if prev is None
        else [{**r, "name": names.get(r["label_id"], r["name"])} for r in prev.to_pylist()]
    )
    held = {row["label_id"] for row in rows}
    rows += [row for row in built if row["label_id"] not in held]
    return pa.Table.from_pylist(sorted(rows, key=lambda row: row["label_id"]), schema=LABELS_SCHEMA)


def _registry_labels(
    client: Any, stage_dir: Path, cache_dir: Path, id2name: dict[str, Any]
) -> pa.Table:
    """Return the registry labels the build gives, checked to extend the newest registry.

    CoralNet assigns the label ids, so an added id may fall between earlier ones.

    Raises:
        SchemaValidationError: The labels do not extend the family's newest registry.
    """
    prev = _previous_labels(client, stage_dir, cache_dir, FAMILY)
    labels = _merge_registry(prev, id2name)
    earlier = LABELS_SCHEMA.empty_table() if prev is None else prev
    check_registry_superset(earlier, labels, external_ids=True)
    return labels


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
        named = ", ".join(f"s{sid}" for sid in lacking)
        raise RuntimeError(f"sources {named} have no completion marker with a completed_at")
    return revisions


def _pool_images(
    client: Any, stage_dir: Path, cache_dir: Path, ref: IngestRef | None
) -> pa.Table | None:
    """Return the images of part ``ref``, fetched into the cache unless staged; None for no ref.

    Raises:
        PinMismatch: The part's ``ingest.json`` differs from ``ref``.
        ChecksumMismatch: A part file differs from its ``ingest.json`` entry.
    """
    if ref is None:
        return None
    prefix = pool_part_prefix(FAMILY, ref.group, ref.ingest_id)
    fetch_pool_objects(client, stage_dir, cache_dir, prefix, ref.sha256)
    _, blobs = read_part((stage_dir, cache_dir), DATASET_BUCKET, FAMILY, ref)
    return pq.read_table(io.BytesIO(blobs[IMAGES_TABLE]))


def _stage_source_part(
    client: Any,
    stage_dir: Path,
    *,
    repo: Publishable,
    source_id: int,
    part: _SourcePart,
    source: SourceInfo,
    command: str,
) -> None:
    """Stage the source's part, and its ``copies.jsonl`` when the part is in the stage dir.

    A part reused from the stage dir gets its plan rewritten, so a rerun restores a lost one.
    """
    group = f"s{source_id}"
    ref, created = stage_group_part(
        client,
        stage_dir,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        group=group,
        kind="points",
        part_tables={IMAGES_TABLE: part.images, POINTS_TABLE: part.points},
        image_store=image_store(DATASET_BUCKET, FAMILY),
        source=source,
        etl_package=ETL_PACKAGE,
        etl_command=command,
        dropped=part.dropped,
        repo=repo,
    )
    part_prefix = pool_part_prefix(FAMILY, group, ref.ingest_id)
    if part.copies and cache_path(stage_dir, DATASET_BUCKET, part_prefix).is_dir():
        write_copies(stage_dir, part_prefix, part.copies)
    state = "staged" if created else "unchanged"
    logger.info("source s%d: part %s %s", source_id, ref.ingest_id, state)


def run_ingest(args: argparse.Namespace, *, client: Any) -> int:
    """Stage a pool part for each source of the build run whose content changed, and the labels.

    The label registry is staged before any part, so a run that stops partway never leaves parts
    without their labels. A source whose images are all dropped stages no part; its drop counts
    are logged and the other sources go on.

    Returns:
        0 when every source has a part, 1 when some source's images were all dropped.

    Raises:
        FileNotFoundError: No repo root holding ``uv.lock`` is found.
        PublishRefused: The git tree is dirty or unpushed, or ``uv.lock`` is missing.
        ValueError: ``MERMAID_CORALNET_BUCKET`` is unset.
        RuntimeError: A source's completion marker is missing, unreadable or has no
            ``completed_at``.
        SchemaValidationError: The build's labels do not extend the newest label registry.
        SourceChanged: An original was replaced between its HEAD and its read.
    """
    repo = publishable_repo(Path(__file__).resolve().parent)
    workers = _workers(args.workers)
    source_bucket, prefix = get_bucket(), get_prefix()
    build = read_build(client, source_bucket, args.build_run, args.source_ids)
    source_ids = sorted(int(sid) for sid in build.images["source_id"].unique())
    markers = read_markers(client, source_bucket, prefix, source_ids, workers=workers)
    revisions = _revisions(markers, source_ids)
    skipped = skipped_of(markers)
    labels = _registry_labels(client, args.stage_dir, args.cache_dir, build.id2name)
    latest = {ref.group: ref for ref in latest_ingests(client, DATASET_BUCKET, FAMILY)}
    checkpoint = checkpoint_path(args.stage_dir, args.build_run, repo.git.sha)
    command, scrape = _command_line(args), f"s3://{source_bucket}/{prefix}/"
    stage_registry(
        client,
        args.stage_dir,
        bucket=DATASET_BUCKET,
        family=FAMILY,
        labels=labels,
        source=SourceInfo(type=SOURCE_TYPE, uri=scrape, revision=args.build_run),
        etl_package=ETL_PACKAGE,
        etl_command=command,
        repo=repo,
    )
    emptied = []
    for sid in source_ids:
        part = _ingest_source(
            client,
            build,
            sid,
            pool=_pool_images(client, args.stage_dir, args.cache_dir, latest.get(f"s{sid}")),
            source_bucket=source_bucket,
            prefix=prefix,
            workers=workers,
            checkpoint=checkpoint,
            skipped=skipped.get(sid, frozenset()),
        )
        if part.images.num_rows == 0:
            logger.error(
                "source s%d: every image was dropped, no part staged: %s", sid, part.dropped
            )
            emptied.append(sid)
            continue
        _stage_source_part(
            client,
            args.stage_dir,
            repo=repo,
            source_id=sid,
            part=part,
            source=SourceInfo(type=SOURCE_TYPE, uri=scrape, revision=revisions[sid]),
            command=command,
        )
    return 1 if emptied else 0
