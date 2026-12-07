"""Fetch pool objects from the dataset bucket into a local cache."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any

from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PinMismatch
from segdata_spec.layout import INGEST_NAME, cache_path
from segdata_spec.manifest import FileEntry, check_file_entry
from segdata_spec.s3 import get_bytes


def _write_atomic(path: Path, data: bytes) -> None:
    """Write via a temp file in the same directory so a reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _cached(cache_dir: Path, key: str) -> tuple[Path, bytes | None]:
    """Return the cache path of ``key`` and its cached bytes, None when not cached."""
    path = cache_path(cache_dir, DATASET_BUCKET, key)
    return path, path.read_bytes() if path.is_file() else None


def fetch_pool_objects(
    client: Any, stage_dir: Path, cache_dir: Path, prefix: str, sha256: str
) -> None:
    """Fetch the ``ingest.json`` under ``prefix`` and the files it lists into ``cache_dir``.

    Nothing is fetched when ``stage_dir`` holds the ``ingest.json``, or for a file already cached.
    Each download is checked before it is cached, and ``ingest.json`` is cached last.

    Raises:
        PinMismatch: The ``ingest.json`` sha256 differs from ``sha256``.
        ChecksumMismatch: A downloaded file differs from its ``ingest.json`` entry.
        botocore.exceptions.ClientError: A GET failed, including a missing object.
    """
    if cache_path(stage_dir, DATASET_BUCKET, prefix + INGEST_NAME).is_file():
        return
    ingest_path, data = _cached(cache_dir, prefix + INGEST_NAME)
    if data is None:
        data = get_bytes(client, DATASET_BUCKET, prefix + INGEST_NAME)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise PinMismatch(f"s3://{DATASET_BUCKET}/{prefix}{INGEST_NAME} does not match its ref")
    for name, raw in json.loads(data)["files"].items():
        path, cached = _cached(cache_dir, prefix + name)
        if cached is None:
            blob = get_bytes(client, DATASET_BUCKET, prefix + name)
            check_file_entry(
                FileEntry.model_validate(raw), blob, f"s3://{DATASET_BUCKET}/{prefix}{name}"
            )
            _write_atomic(path, blob)
    if not ingest_path.is_file():
        _write_atomic(ingest_path, data)
