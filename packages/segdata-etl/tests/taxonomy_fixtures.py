"""A fixture taxonomy staged and published into a fake dataset bucket, shared by the test packages."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa

from segdata_spec import DATASET_BUCKET
from segdata_spec.git import GitState, Publishable
from segdata_spec.manifest import SourceInfo
from segdata_spec.schema import TaxonomyTables
from segdata_spec.stage import stage_taxonomy

CLEAN_GIT = GitState(sha="abcdef1234567", dirty=False, pushed=True)
TAXONOMY_VERSION = "20261101-1234567"


def publish_fixture_taxonomy(client: Any, repo: Path, tables: TaxonomyTables | None = None) -> str:
    """Stage ``tables``, by default a three-attribute taxonomy, and copy it into ``client``'s
    dataset bucket; return its sha256."""
    tables = tables or TaxonomyTables(
        benthic_attributes=pa.table(
            {
                "id": ["ba-acro", "ba-sand", "ba-hc"],
                "name": ["Acropora", "Sand", "Hard coral"],
                "parent_id": [None, None, None],
            }
        ),
        growth_forms=pa.table({"id": ["g1"], "name": ["Branching"]}),
    )
    stage_dir = repo.parent / "taxonomy-stage"
    _, sha = stage_taxonomy(
        stage_dir,
        bucket=DATASET_BUCKET,
        name="mermaid-benthic",
        version=TAXONOMY_VERSION,
        tables=tables,
        etl_package="segdata-etl",
        etl_command="segdata taxonomy",
        source=SourceInfo(type="mermaid-api", uri="https://api.test", revision="r1"),
        repo=Publishable(git=CLEAN_GIT, uv_lock_sha256="0" * 64),
    )
    root = stage_dir / DATASET_BUCKET
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        client.put(DATASET_BUCKET, path.relative_to(root).as_posix(), path.read_bytes())
    return sha
