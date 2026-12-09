"""Shared fixtures for the split builder and leakage tests.

``FixtureCache`` stages tiny dataset and taxonomy versions through ``segdata_spec.stage`` into a local
cache laid out as ``sync`` writes it, so ``sync`` then finds every table cached and never calls S3.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pytest
from s3_fake import FakeS3
from v1_fixture import rewrite_staged_manifest, stage_v1_version

from segdata_spec.git import GitState, RepoState
from segdata_spec.manifest import (
    ImageStore,
    IngestRef,
    ParentRef,
    Pin,
    RegistryRef,
    Selection,
    SourceInfo,
)
from segdata_spec.schema import DatasetTables, TaxonomyTables
from segdata_spec.stage import stage_taxonomy

BUCKET = "seg-bucket"
CLEAN_GIT = GitState(sha="abcdef1234567", dirty=False)
STORE = ImageStore(bucket="img-bucket", prefix="images/", owner="segdata")
SOURCE = SourceInfo(type="test", uri="s3://src/", revision="r1")
SELECTION = Selection(
    path="configs/datasets/test.yaml", git_sha="abc", sha256="d" * 64, policy="latest"
)


def pool_fields(ingests: tuple[IngestRef, ...]) -> dict[str, object]:
    """The manifest fields that make a version schema_version 3, resolved from ``ingests``."""
    return {
        "pool": "test-pool",
        "ingests": ingests,
        "labels_ingest": RegistryRef(ingest_id="20261206-fedcba9", sha256="e" * 64),
        "selection": SELECTION,
    }


def images_table(rows: list[tuple[str, str, str | None, int]]) -> pa.Table:
    """Build ``images.parquet`` from ``(image_id, group, crc64nvme, size)`` rows."""
    n = len(rows)
    return pa.table(
        {
            "image_id": [r[0] for r in rows],
            "key": [f"{r[0]}.jpg" for r in rows],
            "etag": ["0" * 32] * n,
            "size": [r[3] for r in rows],
            "crc64nvme": [r[2] for r in rows],
            "media_type": ["image/jpeg"] * n,
            "width": [4] * n,
            "height": [4] * n,
            "group": [r[1] for r in rows],
            "mask_key": pa.nulls(n, pa.string()),
            "mask_etag": pa.nulls(n, pa.string()),
            "mask_size": pa.nulls(n, pa.int64()),
            "mask_crc64nvme": pa.nulls(n, pa.string()),
            "source_fingerprint": ["fp"] * n,
            "source_name": pa.nulls(n, pa.string()),
            "attrs": pa.nulls(n, pa.string()),
        }
    )


def labels_table(rows: list[tuple[int, str | None]]) -> pa.Table:
    """Build ``labels.parquet`` from ``(label_id, mermaid_benthic_attribute)`` rows."""
    n = len(rows)
    return pa.table(
        {
            "label_id": [r[0] for r in rows],
            "name": [f"label{r[0]}" for r in rows],
            "mermaid_benthic_attribute_id": pa.nulls(n, pa.string()),
            "mermaid_benthic_attribute": pa.array([r[1] for r in rows], pa.string()),
            "mermaid_growth_form": pa.nulls(n, pa.string()),
            "mermaid_growth_form_id": pa.nulls(n, pa.string()),
            "mapping_source": ["curated"] * n,
        }
    )


def label_counts_table(rows: list[tuple[str, int, int]]) -> pa.Table:
    """Build ``stats/label_counts.parquet`` from ``(image_id, label_id, n)`` rows."""
    return pa.table(
        {
            "image_id": [r[0] for r in rows],
            "label_id": pa.array([r[1] for r in rows], pa.int32()),
            "n": [r[2] for r in rows],
        }
    )


def benthic_attributes_table(rows: list[tuple[str, str, str | None]]) -> pa.Table:
    """Build ``benthic_attributes.parquet`` from ``(id, name, parent_id)`` rows."""
    return pa.table(
        {
            "id": [r[0] for r in rows],
            "name": [r[1] for r in rows],
            "parent_id": pa.array([r[2] for r in rows], pa.string()),
        }
    )


@dataclass
class FixtureCache:
    """Stages versions into ``cache_dir`` under ``BUCKET``; ``published`` holds each taxonomy manifest."""

    cache_dir: Path
    repo_dir: Path
    published: FakeS3 = field(default_factory=FakeS3)

    def dataset(
        self,
        name: str,
        version: str,
        *,
        images: pa.Table,
        labels: pa.Table | None = None,
        label_counts: pa.Table | None = None,
        parents: tuple[ParentRef, ...] = (),
        ingests: tuple[IngestRef, ...] = (),
    ) -> Pin:
        """Stage a version; a non-empty ``ingests`` makes it schema_version 3, otherwise 1."""
        assert not (parents and ingests), "a schema_version 3 version has no parents"
        manifest, sha = stage_v1_version(
            self.cache_dir,
            parents=parents,
            bucket=BUCKET,
            dataset=name,
            version=version,
            kind="points",
            tables=DatasetTables(
                images=images,
                points=pa.table(
                    {
                        "image_id": pa.array([], pa.string()),
                        "row": pa.array([], pa.int32()),
                        "col": pa.array([], pa.int32()),
                        "label_id": pa.array([], pa.int32()),
                        "annotator": pa.array([], pa.string()),
                    }
                ),
                labels=labels if labels is not None else labels_table([]),
                label_counts=(label_counts if label_counts is not None else label_counts_table([])),
            ),
            image_store=STORE,
            etl_package="segdata-etl",
            etl_command="test",
            source=SOURCE,
            repo=RepoState(git=CLEAN_GIT, uv_lock_sha256="0" * 64),
        )
        if ingests:
            _, sha = rewrite_staged_manifest(
                self.cache_dir, BUCKET, manifest, schema_version=3, **pool_fields(ingests)
            )
        return Pin(name=name, version=version, manifest_sha256=sha)

    def taxonomy(self, version: str, benthic_attributes: pa.Table) -> Pin:
        _, sha = stage_taxonomy(
            self.cache_dir,
            bucket=BUCKET,
            name="mermaid-benthic",
            version=version,
            tables=TaxonomyTables(
                benthic_attributes=benthic_attributes,
                growth_forms=pa.table({"id": ["9"], "name": ["Branching"]}),
            ),
            etl_package="segdata-etl",
            etl_command="test",
            source=SOURCE,
            repo=RepoState(git=CLEAN_GIT, uv_lock_sha256="0" * 64),
        )
        pin = Pin(name="mermaid-benthic", version=version, manifest_sha256=sha)
        manifest = self.cache_dir / BUCKET / "taxonomy" / pin.name / version / "manifest.json"
        self.published.put(
            BUCKET, f"taxonomy/{pin.name}/{version}/manifest.json", manifest.read_bytes()
        )
        return pin


@pytest.fixture
def fixture_cache(tmp_path: Path) -> FixtureCache:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_bytes(b"lock-bytes")
    return FixtureCache(cache_dir=tmp_path / "cache", repo_dir=repo)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
