"""Thin S3 helpers for the CoralNet scraper."""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd
from botocore.exceptions import ClientError

from segdata_spec import DATASET_BUCKET
from segdata_spec.layout import image_prefix

_MISSING_KEY_CODES = ("404", "NoSuchKey", "NotFound")
_DELETE_BATCH_SIZE = 1000  # the DeleteObjects API limit
_CHUNK_KEY = re.compile(r"/page-(\d+)\.csv$")
_SOURCE_FOLDER = re.compile(r"/s(\d+)/$")
_POOLED_IMAGE_NAME = re.compile(r"(\d+)(?:~[^/.]*)?\.[^/.]+")

MARKER_TOTAL_IMAGES_KEY = "total_images"
MARKER_SKIPPED_IDS_KEY = "skipped_image_ids"
MARKER_SKIP_REASON_KEY = "skip_reason"


@dataclass
class CompleteMarker:
    """The content of a source's ``_complete.json``."""

    source_id: int
    scraper_version: str
    completed_at: str
    total_images: int
    stats: dict[str, int]
    warnings: list[str]
    skipped_image_ids: list[int] = field(default_factory=list)
    skip_reason: str = ""

    def to_json(self) -> dict[str, Any]:
        """Return the marker document.

        ``stats`` holds the counts other than ``total_images``. ``skipped_image_ids`` (sorted)
        and ``skip_reason`` appear only when an image was skipped.
        """
        document: dict[str, Any] = {
            "source_id": self.source_id,
            "scraper_version": self.scraper_version,
            "completed_at": self.completed_at,
            MARKER_TOTAL_IMAGES_KEY: self.total_images,
            **self.stats,
            "warnings": self.warnings,
        }
        if self.skipped_image_ids:
            document[MARKER_SKIPPED_IDS_KEY] = sorted(self.skipped_image_ids)
            document[MARKER_SKIP_REASON_KEY] = self.skip_reason
        return document


def base_prefix_folder(base_prefix: str) -> str:
    """Return the key prefix ``<base_prefix>/`` that holds every source folder."""
    return f"{base_prefix.strip('/')}/"


def source_prefix(base_prefix: str, source_id: int) -> str:
    """Return the key prefix ``<base_prefix>/s<source_id>/`` for one source."""
    return f"{base_prefix_folder(base_prefix)}s{source_id}/"


def source_id_of_prefix(folder: str) -> int | None:
    """Return the source id of a listed folder like ``<prefix>/s42/``, or None for any other."""
    m = _SOURCE_FOLDER.search(folder)
    return int(m.group(1)) if m else None


def run_report_key(base_prefix: str, started_at: datetime, run_suffix: str) -> str:
    """Return the S3 key of a run report: ``<prefix>/_runs/<UTC time>-<suffix>.json``."""
    stamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    return f"{base_prefix.strip('/')}/_runs/{stamp}-{run_suffix}.json"


def discovered_source_ids_key(base_prefix: str) -> str:
    """Return the S3 key of the saved source listing, ``_meta/discovered_source_ids.json``."""
    return f"{base_prefix.strip('/')}/_meta/discovered_source_ids.json"


def object_key_annotation_csv(base_prefix: str, source_id: int) -> str:
    """Return the S3 key of a source's ``annotations.csv``."""
    return f"{source_prefix(base_prefix, source_id)}annotations.csv"


def object_key_image_list_csv(base_prefix: str, source_id: int) -> str:
    """Return the S3 key of a source's ``image_list.csv``."""
    return f"{source_prefix(base_prefix, source_id)}image_list.csv"


def object_key_labelset_csv(base_prefix: str, source_id: int) -> str:
    """Return the S3 key of a source's ``labelset.csv``."""
    return f"{source_prefix(base_prefix, source_id)}labelset.csv"


def object_key_metadata_csv(base_prefix: str, source_id: int) -> str:
    """Return the S3 key of a source's ``metadata.csv``."""
    return f"{source_prefix(base_prefix, source_id)}metadata.csv"


def images_prefix(base_prefix: str, source_id: int) -> str:
    """Return the key prefix ``<source prefix>images/`` of a source's image objects."""
    return f"{source_prefix(base_prefix, source_id)}images/"


def object_key_image(base_prefix: str, source_id: int, image_id: str) -> str:
    """Return the S3 key of one source image, ``images/<image_id>.jpg``."""
    return f"{images_prefix(base_prefix, source_id)}{image_id}.jpg"


def object_key_complete_marker(base_prefix: str, source_id: int) -> str:
    """Return the S3 key of a source's completion marker, ``_complete.json``."""
    return f"{source_prefix(base_prefix, source_id)}_complete.json"


def partial_prefix(base_prefix: str, source_id: int) -> str:
    """Return the key prefix ``<source prefix>_partial/`` of a source's unfinished work."""
    return f"{source_prefix(base_prefix, source_id)}_partial/"


def partial_key(s3_prefix: str, source_id: int, name: str) -> str:
    """Return the key of the file ``name`` in a source's ``_partial/``."""
    return f"{partial_prefix(s3_prefix, source_id)}{name}"


def partial_chunk_key(base_prefix: str, source_id: int, page: int) -> str:
    """Return the key of the saved export chunk of ``page``, ``_partial/page-<page>.csv``."""
    return partial_key(base_prefix, source_id, f"page-{page}.csv")


def chunk_page(key: str) -> int | None:
    """Return the page number of an export chunk key, or None for any other key."""
    m = _CHUNK_KEY.search(key)
    return int(m.group(1)) if m else None


def key_exists(client: Any, bucket: str, key: str) -> bool:
    """Return whether an object with exactly ``key`` exists in ``bucket``."""
    # S3 lists keys in order, so an exact match is the first key under its own prefix.
    resp = client.list_objects_v2(Bucket=bucket, Prefix=key, MaxKeys=1)
    return any(o["Key"] == key for o in resp.get("Contents", []))


def object_size(client: Any, bucket: str, key: str) -> int | None:
    """Return the size in bytes of the object at ``key``, or None when it does not exist.

    Other ClientErrors propagate.
    """
    try:
        return int(client.head_object(Bucket=bucket, Key=key)["ContentLength"])
    except ClientError as e:
        if e.response["Error"]["Code"] in _MISSING_KEY_CODES:
            return None
        raise


def read_json_s3(client: Any, bucket: str, key: str) -> Any:
    """Return the parsed JSON document at ``key``, or None when the key is missing.

    Other ClientErrors propagate.
    """
    try:
        response = client.get_object(Bucket=bucket, Key=key)
    except ClientError as e:
        if e.response["Error"]["Code"] in _MISSING_KEY_CODES:
            return None
        raise
    return json.loads(response["Body"].read())


def write_json_s3(client: Any, bucket: str, key: str, document: Any) -> None:
    """Upload ``document`` as JSON to ``key`` in ``bucket``, replacing any existing object."""
    client.put_object(
        Bucket=bucket, Key=key, Body=json.dumps(document), ContentType="application/json"
    )


def object_sizes(client: Any, bucket: str, prefix: str) -> dict[str, int]:
    """Return the size in bytes of every object under ``prefix``, across all listing pages."""
    return {
        obj["Key"]: obj["Size"]
        for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for obj in page.get("Contents", [])
    }


def pooled_image_ids(client: Any, sid: int) -> frozenset[int]:
    """Return the ids of source ``sid``'s images in the dataset pool's ``coralnet`` image store.

    The id is the key's file name without a ``~<suffix>`` and the extension, so
    ``images/coralnet/s7/12~0a1b2c3d.png`` yields 12. Keys that do not parse are ignored.
    """
    prefix = f"{image_prefix('coralnet')}s{sid}/"
    keys = object_sizes(client, DATASET_BUCKET, prefix)
    matches = (_POOLED_IMAGE_NAME.fullmatch(k[len(prefix) :]) for k in keys)
    return frozenset(int(m.group(1)) for m in matches if m)


def delete_keys(client: Any, bucket: str, keys: list[str]) -> None:
    """Delete ``keys`` from ``bucket`` in batches of :data:`_DELETE_BATCH_SIZE`.

    Raises:
        RuntimeError: If a response reports per-key errors; names the first failed key, its
            code and the number of failed keys in that batch.
    """
    for start in range(0, len(keys), _DELETE_BATCH_SIZE):
        batch = keys[start : start + _DELETE_BATCH_SIZE]
        response = client.delete_objects(
            Bucket=bucket,
            Delete={"Objects": [{"Key": k} for k in batch], "Quiet": True},
        )
        errors = response.get("Errors") or []
        if errors:
            first = errors[0]
            raise RuntimeError(
                f"Could not delete {len(errors)} key(s) from s3://{bucket}; "
                f"first: {first.get('Key')} ({first.get('Code')})"
            )


def delete_prefix(client: Any, bucket: str, prefix: str) -> None:
    """Delete every object whose key starts with ``prefix``, across all listing pages."""
    delete_keys(client, bucket, list(object_sizes(client, bucket, prefix)))


def upload_csv_body(
    client: Any,
    *,
    bucket: str,
    key: str,
    csv_text: str,
) -> None:
    """Upload ``csv_text`` to ``key`` in ``bucket`` with a ``text/csv`` content type."""
    client.put_object(Bucket=bucket, Key=key, Body=csv_text, ContentType="text/csv")


def read_csv_s3(client: Any, bucket: str, key: str, **read_csv_kwargs: Any) -> pd.DataFrame | None:
    """Read a CSV from S3 into a DataFrame, or return None when the key is missing.

    Other ClientErrors propagate.
    """
    try:
        response = client.get_object(Bucket=bucket, Key=key)
    except ClientError as e:
        if e.response["Error"]["Code"] in _MISSING_KEY_CODES:
            return None
        raise
    return pd.read_csv(io.BytesIO(response["Body"].read()), **read_csv_kwargs)
