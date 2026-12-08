"""Fixtures shared by the external ingest tests: ingested files, a fixture taxonomy, run helpers.

Every ingest reads its ingest prefix and the taxonomy from one ``FakeS3`` and stages one pool part
per group and the label registry under a local ``--stage-dir``; plan files are read as JSON lines.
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
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from s3_fake import FakeS3, crc64nvme
from taxonomy_fixtures import CLEAN_GIT, TAXONOMY_VERSION, publish_fixture_taxonomy

from segdata_etl import cli
from segdata_etl.common.ingested import IngestedDataset, IngestedObject
from segdata_etl.common.manifest import IngestManifest, IngestSource, build_manifest
from segdata_etl.common.release import INGEST_BUCKET, S3Target, ingest_prefix
from segdata_etl.label_maps.curated import curated_source
from segdata_spec import DATASET_BUCKET
from segdata_spec.layout import INGEST_NAME, LABELS_DIR
from segdata_spec.pool import IngestPart, LabelRegistry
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


def ingested_dataset(
    dataset: str, annotations: pd.DataFrame, classes: dict[str, int], keys: list[str]
) -> IngestedDataset:
    """Return an in-memory ingested prefix of ``dataset`` listing ``keys``, each with etag ``e-<key>``."""
    return IngestedDataset(
        name=dataset,
        bucket=INGEST_BUCKET,
        prefix=ingest_prefix(dataset) + "/",
        annotations=annotations,
        classes=classes,
        manifest=IngestManifest.model_validate_json(ingest_manifest_bytes(dataset)),
        manifest_sha256="0" * 64,
        objects={key: IngestedObject(key, f"e-{key}", 10) for key in keys},
    )


def jpeg(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 120, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def png(width: int, height: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (10, 120, 200)).save(buf, format="PNG")
    return buf.getvalue()


def mask_png(values: np.ndarray) -> bytes:
    """Encode a ``(height, width)`` uint8 array as an L PNG, or ``(h, w, 3)`` as an RGB PNG."""
    buf = io.BytesIO()
    Image.fromarray(values.astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def make_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a repo root holding ``uv.lock``, with a clean pushed git state."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "uv.lock").write_text("lock")
    monkeypatch.setattr("segdata_spec.git.find_repo_root", lambda _start: root)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: CLEAN_GIT)
    return root


def ingest_args(dataset: str, stage: Path, taxonomy_sha: str, *extra: str) -> argparse.Namespace:
    """Parse ``segdata pool ingest <dataset>``, with the taxonomy and pool cached next to the stage."""
    argv = ["pool", "ingest", dataset, "--stage-dir", str(stage)]
    argv += ["--cache-dir", str(stage.parent / "cache")]
    argv += ["--taxonomy-version", TAXONOMY_VERSION, "--taxonomy-manifest-sha256", taxonomy_sha]
    return cli.build_parser().parse_args([*argv, "--workers", "2", *extra])


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


@dataclass(frozen=True)
class Part:
    """One staged pool part: its ``ingest.json``, tables and plan files."""

    path: Path
    ingest: IngestPart
    images: pa.Table
    points: pa.Table | None
    label_counts: pa.Table | None
    copies: list[dict[str, Any]]
    uploads: list[dict[str, Any]]


@dataclass(frozen=True)
class Registry:
    """A staged label registry: its ``ingest.json`` and labels."""

    ingest: LabelRegistry
    labels: pa.Table


@dataclass(frozen=True)
class Staged:
    """What one ingest staged: the part of each group by group, and the registry."""

    stage: Path
    parts: dict[str, Part]
    registry: Registry
    taxonomy_sha: str

    def rows(self, table: str) -> list[dict[str, Any]]:
        """Return the rows of the part attribute ``table`` over every part, in group order."""
        return [row for part in self.parts.values() for row in getattr(part, table).to_pylist()]


def _table(path: Path) -> pa.Table | None:
    return pq.read_table(path) if path.exists() else None


def _open_part(path: Path) -> Part:
    return Part(
        path=path,
        ingest=IngestPart.model_validate_json((path / INGEST_NAME).read_bytes()),
        images=pq.read_table(path / IMAGES_TABLE),
        points=_table(path / POINTS_TABLE),
        label_counts=_table(path / LABEL_COUNTS_TABLE),
        copies=_jsonl(path / "copies.jsonl"),
        uploads=_jsonl(path / "uploads.jsonl"),
    )


def open_staged(stage: Path, family: str, taxonomy_sha: str) -> Staged:
    """Open the one staged part of each group of ``family`` and its one staged registry."""
    root = stage / DATASET_BUCKET / "pool" / family
    parts = {}
    for group in sorted(p for p in root.iterdir() if p.name != LABELS_DIR):
        (path,) = group.iterdir()
        parts[group.name] = _open_part(path)
    (registry,) = (root / LABELS_DIR).iterdir()
    return Staged(
        stage=stage,
        parts=parts,
        registry=Registry(
            ingest=LabelRegistry.model_validate_json((registry / INGEST_NAME).read_bytes()),
            labels=pq.read_table(registry / LABELS_TABLE),
        ),
        taxonomy_sha=taxonomy_sha,
    )


def stage_pool(dataset: str, s3: FakeS3, repo: Path, tmp_path: Path, *, status: int = 0) -> Staged:
    """Publish the fixture taxonomy, run ``pool ingest <dataset>`` expecting ``status``, open the stage."""
    stage = tmp_path / "stage"
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    args = ingest_args(dataset, stage, taxonomy_sha)
    assert args.run(args, s3) == status
    return open_staged(stage, dataset, taxonomy_sha)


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


def assert_copies_match_sources(staged: Staged, sources: Mapping[str, tuple[str, bytes]]) -> None:
    """Assert each part's ``copies.jsonl`` plans one copy per image of that part only.

    ``sources`` maps each image id to the full ingested key and the bytes it holds; together the
    parts hold exactly its image ids.
    """
    dataset = staged.registry.ingest.family
    assert sorted(row["image_id"] for row in staged.rows("images")) == sorted(sources)
    for part in staged.parts.values():
        rows = {row["image_id"]: row for row in part.images.to_pylist()}
        assert part.copies == [
            {
                "src_bucket": INGEST_BUCKET,
                "src_key": sources[image_id][0],
                "src_etag": ingested_etag(sources[image_id][1]),
                "dst_bucket": DATASET_BUCKET,
                "dst_key": f"images/{dataset}/{rows[image_id]['key']}",
                **probed_columns(sources[image_id][1]),
            }
            for image_id in sorted(rows)
        ]


def assert_curated_label_mapping(registry: Registry, dataset: str) -> None:
    """Assert the registry's label mapping is the curated map of ``dataset`` over its labels."""
    mapping = registry.ingest.label_mapping
    assert mapping is not None
    assert mapping.source == "curated"
    assert mapping.n_labels == registry.labels.num_rows
    assert mapping.git_ref == CLEAN_GIT.sha
    assert mapping.sha256 == curated_source(dataset).sha256
