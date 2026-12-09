"""The CoralNet dataset tables of a scrape, one group ``s<id>`` per source.

Each annotated image is listed at its source and probed once (a HEAD, then its header, or a full
read for a multipart or CRC-less object) for the values its server-side copy will carry, and
turned into ``images.parquet``, ``points.parquet`` and ``labels.parquet`` rows.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from coralnet_scraper.s3_io import (
    images_prefix,
    object_key_image,
    object_key_image_list_csv,
    read_csv_s3,
)
from segdata_etl.common.copy_plan import (
    ImageHeader,
    ImageOutcome,
    ObjectFacts,
    probe_image,
)
from segdata_etl.common.points import drop_points_outside
from segdata_etl.common.s3_objects import EXTENSIONS, head_with_checksum
from segdata_etl.datasets.coralnet.known_exclusions import group_of
from segdata_spec import DATASET_BUCKET
from segdata_spec.layout import image_prefix
from segdata_spec.s3 import norm_etag
from segdata_spec.schema import (
    IMAGES_SCHEMA,
    LABELS_SCHEMA,
    POINTS_SCHEMA,
)

from .annotations import _IMAGE_LIST_NAME, derive_image_id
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
_SOURCE_MISSING = "source_missing"
_SKIPPED = "skipped_by_scraper"
# The reason ``probe_image`` drops an image under.
_UNREADABLE = "image_unreadable_header"
# The reason the external ingests count a point outside its image under.
_OUT_OF_BOUNDS = "points_out_of_bounds"
# Images, every point of which was out of bounds.
_ALL_OUT_OF_BOUNDS = "all_points_out_of_bounds"
# A stored key: its stem, an optional CRC suffix, then the extension.
_STORED_KEY = re.compile(r"(?P<stem>.+?)(?:~[0-9a-f]{8})?\.[^./]+")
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
class ScrapeTables:
    """The probed images and their points, at each image's probed size, and the dropped counts.

    ``from_store`` holds the ids of the images probed in the image store, under their stored key.
    """

    images: pa.Table
    points: pa.Table
    dropped: dict[str, int]
    from_store: frozenset[str]


def stored_by_stem(keys: Iterable[str]) -> dict[str, list[str]]:
    """Group image-store keys, relative to ``IMAGE_PREFIX``, by ``s<id>/<image_id>`` stem.

    A key's stem drops its extension and any ``~<crc8>`` suffix; each stem's keys are sorted.

    Raises:
        ValueError: A key has no extension.
    """
    by_stem: dict[str, list[str]] = {}
    for key in sorted(keys):
        relative = key[len(IMAGE_PREFIX) :]
        match = _STORED_KEY.fullmatch(relative)
        if match is None:
            raise ValueError(f"image store key {key!r} has no extension")
        by_stem.setdefault(match["stem"], []).append(relative)
    return by_stem


def labels_table(id2name: dict[str, Any]) -> pa.Table:
    """One identity-mapped label row per id2name entry, sorted by id."""
    rows = [
        {
            "label_id": int(label_id),
            "name": "None" if label_id == _NONE_NAMED_LABEL else value,
            "mermaid_benthic_attribute_id": None,
            "mermaid_benthic_attribute": None,
            "mermaid_growth_form": None,
            "mermaid_growth_form_id": None,
            "mapping_source": "identity",
        }
        for label_id, value in sorted(id2name.items(), key=lambda item: int(item[0]))
    ]
    return pa.Table.from_pylist(rows, schema=LABELS_SCHEMA)


def _annotated_images(annotations: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """One row per annotated image: its ``source_id``, ``image_id`` and scrape key ``s3_key``."""
    images = annotations[["source_id", "image_id"]].drop_duplicates().reset_index(drop=True)
    keys = [
        object_key_image(prefix, int(sid), str(iid))
        for sid, iid in zip(images["source_id"], images["image_id"], strict=True)
    ]
    return images.assign(image_id=images["image_id"].astype(str), s3_key=keys)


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


def _object_row(
    source_id: int, image_id: str, facts: ObjectFacts, header: ImageHeader, key: str | None
) -> dict[str, Any]:
    """The probed object's row; ``key`` is the stored key of an image the store holds, else None."""
    return {
        "width": header.width,
        "height": header.height,
        "image_id": image_id,
        "key": key or _image_key(source_id, image_id, header.media_type),
        "media_type": header.media_type,
        "etag": facts.etag,
        "size": facts.size,
        "crc64nvme": facts.crc64nvme,
        "source_fingerprint": facts.source_etag,
    }


def _probe_one(client: Any, image: Mapping[str, Any]) -> ImageOutcome:
    """Probe one image once where it is held; a drop is ``source_missing`` or ``image_unreadable_header``.

    ``image`` names the ``probe_bucket`` and ``probe_key`` it is read from, and its ``stored_key``
    when it is read from the image store.
    """
    image_id, source_id = str(image["image_id"]), int(image["source_id"])
    bucket, key, stored_key = image["probe_bucket"], image["probe_key"], image["stored_key"]
    head = head_with_checksum(client, bucket, key)
    if head is None:
        return ImageOutcome(image_id, dropped=_SOURCE_MISSING)
    return probe_image(
        client,
        bucket,
        image_id,
        key,
        head,
        lambda facts, header: _object_row(source_id, image_id, facts, header, stored_key),
    )


def _kept_frame(outcomes: Sequence[ImageOutcome]) -> pd.DataFrame:
    rows = [{c: o.row[c] for c in _OBJECT_COLUMNS} for o in outcomes if o.row is not None]
    return pd.DataFrame(rows, columns=_OBJECT_COLUMNS)


def _probe_pending(client: Any, pending: pd.DataFrame, *, workers: int) -> list[ImageOutcome]:
    """Probe ``pending`` in batches on ``workers`` threads; return every outcome."""
    columns = ["image_id", "source_id", "probe_bucket", "probe_key", "stored_key"]
    images = pending[columns].to_dict("records")
    outcomes: list[ImageOutcome] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(images), _PROBE_BATCH):
            batch = images[start : start + _PROBE_BATCH]
            outcomes += pool.map(lambda image: _probe_one(client, image), batch)
            logger.info("probed %d of %d images", start + len(batch), len(images))
    return outcomes


def _scrape_targets(rows: pd.DataFrame, bucket: str) -> pd.DataFrame:
    """Point each listed row's probe at its scrape object."""
    return rows.drop(columns=["source_fingerprint"]).assign(
        probe_bucket=bucket, probe_key=rows["s3_key"], stored_key=None
    )


def _store_targets(
    missing: pd.DataFrame, names: pd.DataFrame, stored: Mapping[str, list[str]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``missing`` into the images the store holds, pointed at their stored key, and the rest.

    Raises:
        ValueError: The store holds more than one key for an image.
    """
    stems = [
        f"{group_of(int(sid))}/{iid}"
        for sid, iid in zip(missing["source_id"], missing["image_id"], strict=True)
    ]
    ambiguous = {stem: stored[stem] for stem in stems if stem in stored and len(stored[stem]) > 1}
    if ambiguous:
        raise ValueError(f"the image store holds more than one key for images: {ambiguous}")
    held = pd.Series([stem in stored for stem in stems], index=missing.index, dtype=bool)
    keys = [stored[stem][0] for stem in stems if stem in stored]
    targets = missing[held].assign(
        probe_bucket=DATASET_BUCKET, probe_key=[IMAGE_PREFIX + k for k in keys], stored_key=keys
    )
    return targets.merge(names, on="image_id", how="left"), missing[~held]


def refuse_suffixed_keys(keys: Iterable[str]) -> None:
    """Refuse overrides that name images keyed with a ``~<crc8>`` suffix.

    Raises:
        ValueError: A key in ``keys`` is suffixed, so its bytes changed since an override was made.
    """
    suffixed = sorted(k for k in keys if "~" in PurePosixPath(k).stem)
    if suffixed:
        raise ValueError(f"overrides name images whose bytes changed since: {suffixed}")


def _record_drops(outcomes: Sequence[ImageOutcome], dropped: Counter[str]) -> None:
    """Add the probe's drops to ``dropped`` by reason, logging the image ids of each reason."""
    for reason in (_SOURCE_MISSING, _UNREADABLE):
        ids = sorted(o.image_id for o in outcomes if o.dropped == reason)
        if ids:
            logger.warning("%d images dropped as %s: %s", len(ids), reason, ids)
        dropped[reason] += len(ids)


def _with_objects(rows: pd.DataFrame, objects: pd.DataFrame) -> pd.DataFrame:
    """Join each row to its probed object fields by image id; rows without them are dropped."""
    return rows.merge(objects, on="image_id", how="inner")


def _source_key(row: Mapping[str, Any]) -> str:
    source_key: str = json.loads(row["attrs"])["source_key"]
    return source_key


def _record_missing(
    missing: pd.DataFrame, skipped: Mapping[int, frozenset[str]], dropped: Counter[str]
) -> None:
    """Count the images the scrape listing lacks, logging their ids.

    An image its source's marker lists as skipped counts as ``skipped_by_scraper``; the rest as
    ``source_missing``.
    """
    skip = skipped_mask(missing, skipped)
    lost = sorted(missing["image_id"][~skip].tolist())
    if lost:
        logger.warning("%d source originals are missing; dropped image ids: %s", len(lost), lost)
    dropped[_SKIPPED] += int(skip.sum())
    dropped[_SOURCE_MISSING] += len(lost)


def _drop_points_outside_images(
    points: pa.Table, images: pa.Table, dropped: Counter[str]
) -> tuple[pa.Table, pa.Table]:
    """Drop the points outside their image's size, then the images left with no point.

    Returns the kept points, in order, and the kept images. The points are counted in
    ``dropped`` as ``points_out_of_bounds``, the images as ``all_points_out_of_bounds``.
    """
    kept, by_group, emptied = drop_points_outside(points, images)
    dropped[_OUT_OF_BOUNDS] += sum(by_group.values())
    dropped[_ALL_OUT_OF_BOUNDS] += len(emptied)
    in_bounds = pc.invert(
        pc.is_in(images.column("image_id"), pa.array(sorted(emptied), pa.string()))
    )
    return kept, images.filter(in_bounds)


def scrape_tables(
    client: Any,
    bucket: str,
    prefix: str,
    annotations: pd.DataFrame,
    skipped: Mapping[int, frozenset[str]],
    stored: Mapping[str, list[str]],
    *,
    workers: int,
    override_ids: frozenset[str] = frozenset(),
) -> ScrapeTables:
    """Probe each annotated image of ``annotations`` once and build its images and points rows.

    An image the scrape listing lacks is probed in the image store when ``stored``, the store's
    keys by stem (see ``stored_by_stem``), holds it, and keeps its stored key. An image neither
    holds, or whose header is unreadable, is dropped with its points; so are points outside their
    image and an image left with none. No image is probed before the ``override_ids`` images held
    in the store are checked for a suffixed key.

    Raises:
        RuntimeError: A source has no image_list.csv.
        ValueError: An image_list names an image twice, the store holds more than one key for
            an image the scrape lacks, or an ``override_ids`` image is held under a suffixed key.
        SourceChanged: An original was replaced between its HEAD and its read.
    """
    annotated = _annotated_images(annotations, prefix)
    source_ids = sorted(int(sid) for sid in annotated["source_id"].unique())
    etags, names = _gather_sources(client, bucket, prefix, source_ids)
    rows, absent = _attach_sources(annotated, etags, names)
    in_store, lost = _store_targets(annotated[annotated["image_id"].isin(absent)], names, stored)
    dropped: Counter[str] = Counter()
    refuse_suffixed_keys(in_store.loc[in_store["image_id"].isin(override_ids), "stored_key"])
    _record_missing(lost, skipped, dropped)
    targets = pd.concat([_scrape_targets(rows, bucket), in_store], ignore_index=True)
    outcomes = _probe_pending(client, targets, workers=workers)
    _record_drops(outcomes, dropped)
    probed = _with_objects(targets, _kept_frame(outcomes))
    kept = annotations[annotations["image_id"].astype(str).isin(set(probed["image_id"]))]
    points, images = _drop_points_outside_images(
        _points_table(kept), _images_table(probed), dropped
    )
    from_store = set(in_store["image_id"]) & set(images.column("image_id").to_pylist())
    return ScrapeTables(
        images=images, points=points, dropped=dict(dropped), from_store=frozenset(from_store)
    )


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
