"""Raw-ingest writer: S3 JSON and parquet puts, key listing, and bulk file upload."""

from __future__ import annotations

import io
import json
import logging
from collections.abc import Collection
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from segdata_spec.s3 import exists

if TYPE_CHECKING:
    from .manifest import IngestManifest

logger = logging.getLogger(__name__)


INGEST_BUCKET = "dev-datamermaid-sm-sources"
MANIFEST_NAME = "manifest.json"
CLASSES_NAME = "classes.json"


def ingest_prefix(dataset_name: str) -> str:
    """Return the key prefix, without a trailing slash, that ``dataset_name`` is ingested under."""
    return f"external_validation_datasets/{dataset_name}"


@dataclass(frozen=True)
class S3Target:
    """Destination bucket and key prefix; ``dry_run`` suppresses every write."""

    bucket: str
    prefix: str
    dry_run: bool


@dataclass(frozen=True)
class RawBuild:
    """What a raw ingest publishes, built from its raw tree before any upload.

    ``uploads`` maps an upload group (``images``, and Benthos's ``labels``) to its ``(local path,
    key under the prefix)`` pairs. ``details_inputs`` holds what the dataset's ``details`` step
    reads.
    """

    annotations: pd.DataFrame
    classes: dict[str, Any]
    colors: dict[str, Any]
    uploads: dict[str, list[tuple[Path, str]]]
    dropped: dict[str, int]
    details_inputs: dict[str, Any]


@dataclass(frozen=True)
class UploadBatch:
    """One upload group's ``(local path, key)`` pairs, and whether keys already stored are skipped."""

    group: str
    files: list[tuple[Path, str]]
    skip_existing: bool


def plan_uploads(
    build: RawBuild,
    prefix: str,
    *,
    skip_existing: bool,
    overwrite: bool,
    refreshed_on_overwrite: Collection[str],
) -> list[UploadBatch]:
    """Return one batch per upload group of ``build``, its keys under ``prefix``.

    A group in ``refreshed_on_overwrite`` is derived from the class mapping, so ``overwrite``
    uploads it again even where ``skip_existing`` would skip it.
    """
    return [
        UploadBatch(
            group,
            [(path, f"{prefix}/{suffix}") for path, suffix in files],
            skip_existing and not (overwrite and group in refreshed_on_overwrite),
        )
        for group, files in build.uploads.items()
    ]


def annotations_parquet_name(dataset_name: str) -> str:
    """Return the published annotations parquet file name for ``dataset_name``."""
    return f"{dataset_name}_annotations.parquet"


def preflight(client: Any, target: S3Target, dataset_name: str, *, overwrite: bool) -> None:
    """Raise ``FileExistsError`` if any file ``put_raw_release`` writes already exists.

    Runs on dry-run targets too, so a dry run fails the way the real run would.
    """
    names = [
        annotations_parquet_name(dataset_name),
        CLASSES_NAME,
        "colors.json",
        MANIFEST_NAME,
    ]
    if overwrite:
        return
    for name in names:
        key = f"{target.prefix}/{name}"
        if exists(client, target.bucket, key):
            raise FileExistsError(
                f"s3://{target.bucket}/{key} already exists; pass --overwrite to replace it"
            )


def _put_bytes(
    client: Any, target: S3Target, name: str, body: bytes, content_type: str, *, overwrite: bool
) -> str:
    key = f"{target.prefix}/{name}"
    uri = f"s3://{target.bucket}/{key}"
    if target.dry_run:
        logger.info("[dry-run] would write %s", uri)
        return uri
    if not overwrite and exists(client, target.bucket, key):
        raise FileExistsError(f"{uri} already exists; pass --overwrite to replace it")
    client.put_object(Bucket=target.bucket, Key=key, Body=body, ContentType=content_type)
    logger.info("Wrote %s", uri)
    return uri


def put_json(
    client: Any, target: S3Target, name: str, payload: dict[str, Any], *, overwrite: bool
) -> str:
    """Write ``payload`` as JSON to ``<prefix>/<name>`` and return its s3:// URI."""
    body = json.dumps(payload, indent=2).encode("utf-8")
    return _put_bytes(client, target, name, body, "application/json", overwrite=overwrite)


def put_parquet(
    client: Any,
    target: S3Target,
    name: str,
    df: pd.DataFrame,
    *,
    sort_by: list[str],
    overwrite: bool,
) -> str:
    """Write ``df`` sorted by ``sort_by`` as parquet to ``<prefix>/<name>`` and return its URI."""
    ordered = df.sort_values(sort_by, kind="stable").reset_index(drop=True)
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(ordered, preserve_index=False), buf)
    return _put_bytes(
        client, target, name, buf.getvalue(), "application/octet-stream", overwrite=overwrite
    )


def put_raw_release(
    client: Any,
    target: S3Target,
    *,
    dataset_name: str,
    annotations: pd.DataFrame,
    sort_by: list[str],
    classes: dict[str, Any],
    colors: dict[str, Any],
    manifest: IngestManifest,
    overwrite: bool,
) -> None:
    """Write the dataset files, manifest last so it marks a completed publish."""
    put_parquet(
        client,
        target,
        annotations_parquet_name(dataset_name),
        annotations,
        sort_by=sort_by,
        overwrite=overwrite,
    )
    put_json(client, target, CLASSES_NAME, classes, overwrite=overwrite)
    put_json(client, target, "colors.json", colors, overwrite=overwrite)
    body = manifest.model_dump_json(indent=2).encode("utf-8")
    _put_bytes(client, target, MANIFEST_NAME, body, "application/json", overwrite=overwrite)


def list_keys(client: Any, bucket: str, prefix: str) -> set[str]:
    """Return every object key under ``prefix``."""
    keys: set[str] = set()
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        keys.update(obj["Key"] for obj in page.get("Contents", []))
    return keys


def upload_files(
    client: Any,
    target: S3Target,
    files: list[tuple[Path, str]],
    *,
    workers: int,
    skip_existing: bool,
) -> int:
    """Upload ``(local_path, key)`` pairs concurrently; return how many were (or would be) sent."""
    pending = files
    if skip_existing:
        existing = list_keys(client, target.bucket, target.prefix)
        pending = [(path, key) for path, key in files if key not in existing]
    if target.dry_run:
        logger.info("[dry-run] would upload %d of %d files", len(pending), len(files))
        return len(pending)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Draining the iterator re-raises the first worker failure.
        list(
            pool.map(lambda item: client.upload_file(str(item[0]), target.bucket, item[1]), pending)
        )
    return len(pending)


def upload_batches(
    client: Any, target: S3Target, batches: list[UploadBatch], *, workers: int
) -> dict[str, int]:
    """Upload each batch in order; return how many files each group sent."""
    return {
        batch.group: upload_files(
            client, target, batch.files, workers=workers, skip_existing=batch.skip_existing
        )
        for batch in batches
    }
