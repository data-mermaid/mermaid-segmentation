"""Helpers shared by the external build tests: ingested files, a clean repo, the staged version.

Each build reads its ingest prefix and the fixture taxonomy from one ``FakeS3`` and stages one
dataset version under a local ``--stage-dir``; plan files are read as JSON lines.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from s3_fake import FakeS3, crc64nvme
from taxonomy_fixtures import CLEAN_GIT, TAXONOMY_VERSION, publish_fixture_taxonomy

from segdata_etl import cli
from segdata_etl.common.manifest import IngestSource, build_manifest
from segdata_etl.common.release import INGEST_BUCKET, S3Target, ingest_prefix
from segdata_spec import DATASET_BUCKET
from segdata_spec.layout import MANIFEST_NAME
from segdata_spec.manifest import Manifest
from segdata_spec.schema import IMAGES_TABLE, LABEL_COUNTS_TABLE, LABELS_TABLE, POINTS_TABLE


def ingest_manifest_bytes(dataset: str, dropped: Mapping[str, int] | None = None) -> bytes:
    """Return the ``manifest.json`` ``segdata ingest`` writes for ``dataset``, via ``build_manifest``."""
    manifest = build_manifest(
        dataset,
        IngestSource(
            citation="Fixture et al. (2020)",
            raw_data_url="https://example.test",
            license="CC BY 4.0",
        ),
        S3Target(INGEST_BUCKET, ingest_prefix(dataset), dry_run=False),
        image_key_template="images/{image_id}",
        parquet_columns={},
        dropped=dict(dropped or {}),
        images_uploaded=0,
        details={},
    )
    return manifest.model_dump_json().encode()


def jpeg(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 120, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def png(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


def mask_png(values: np.ndarray) -> bytes:
    """Encode a ``(height, width)`` array as an 8-bit L PNG."""
    buf = io.BytesIO()
    Image.fromarray(values.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root holding ``uv.lock``, with a clean pushed git state."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_text("lock")
    monkeypatch.setattr("segdata_spec.git.find_repo_root", lambda _start: root)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: CLEAN_GIT)
    return root


def build_args(dataset: str, stage: Path, taxonomy_sha: str) -> argparse.Namespace:
    """Parse ``segdata build <dataset>`` with ``stage`` as the stage dir."""
    argv = ["build", dataset, "--stage-dir", str(stage), "--workers", "2"]
    argv += ["--taxonomy-version", TAXONOMY_VERSION, "--taxonomy-manifest-sha256", taxonomy_sha]
    return cli.build_parser().parse_args(argv)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


@dataclass(frozen=True)
class Version:
    """One staged dataset version: its manifest, tables and plan files."""

    path: Path
    manifest: Manifest
    images: pa.Table
    points: pa.Table | None
    labels: pa.Table
    label_counts: pa.Table
    copies: list[dict[str, Any]]
    uploads: list[dict[str, Any]]


def open_version(stage: Path, dataset: str) -> Version:
    """Open the one version of ``dataset`` staged under ``stage``."""
    (path,) = (stage / DATASET_BUCKET / "datasets" / dataset).iterdir()
    points = path / POINTS_TABLE
    return Version(
        path=path,
        manifest=Manifest.model_validate_json((path / MANIFEST_NAME).read_bytes()),
        images=pq.read_table(path / IMAGES_TABLE),
        points=pq.read_table(points) if points.exists() else None,
        labels=pq.read_table(path / LABELS_TABLE),
        label_counts=pq.read_table(path / LABEL_COUNTS_TABLE),
        copies=_jsonl(path / "copies.jsonl"),
        uploads=_jsonl(path / "uploads.jsonl"),
    )


def stage_build(dataset: str, s3: FakeS3, repo: Path, tmp_path: Path) -> Version:
    """Publish the fixture taxonomy, run ``build <dataset>`` and open the staged version."""
    stage = tmp_path / "stage"
    args = build_args(dataset, stage, publish_fixture_taxonomy(s3, repo))
    assert args.run(args, s3) == 0
    return open_version(stage, dataset)


def ingested_etag(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()  # noqa: S324


def probed_columns(data: bytes, prefix: str = "") -> dict[str, Any]:
    """Return the unquoted etag, size and crc64nvme a single-part object of ``data`` carries."""
    return {
        f"{prefix}etag": ingested_etag(data),
        f"{prefix}size": len(data),
        f"{prefix}crc64nvme": crc64nvme(data),
    }


def crc8(data: bytes) -> str:
    """Return the first 8 hex digits of the CRC64NVME of ``data``, a changed object's key suffix."""
    return base64.b64decode(crc64nvme(data)).hex()[:8]


def no_mask() -> dict[str, Any]:
    return {"mask_key": None, "mask_etag": None, "mask_size": None, "mask_crc64nvme": None}


def copy_entry(src_key: str, data: bytes, dst_key: str) -> dict[str, Any]:
    """Return the ``copies.jsonl`` entry of an ingested object copied to ``dst_key``."""
    return {
        "src_bucket": INGEST_BUCKET,
        "src_key": src_key,
        "src_etag": ingested_etag(data),
        "dst_bucket": DATASET_BUCKET,
        "dst_key": dst_key,
        **probed_columns(data),
    }
