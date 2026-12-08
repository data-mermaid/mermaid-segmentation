"""MERMAID annotation, taxonomy and source-bucket fixtures shared by the MERMAID ingest tests."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from s3_fake import FakeS3
from taxonomy_fixtures import CLEAN_GIT

from segdata_spec import DATASET_BUCKET
from segdata_spec.git import Publishable
from segdata_spec.manifest import SourceInfo
from segdata_spec.schema import TaxonomyTables
from segdata_spec.stage import stage_taxonomy

SRC_BUCKET = "coral-reef-training"
PARQUET_KEY = "mermaid/mermaid_confirmed_annotations.parquet"
CUTOFF = "2026-08-12"
BEFORE = datetime(2026, 8, 1, tzinfo=UTC)

_ANNOTATION_SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("image_id", pa.string()),
        ("point_id", pa.string()),
        ("row", pa.int64()),
        ("col", pa.int64()),
        ("benthic_attribute_id", pa.string()),
        ("benthic_attribute_name", pa.string()),
        ("growth_form_id", pa.string()),
        ("growth_form_name", pa.string()),
        ("updated_on", pa.timestamp("us", tz="UTC")),
        ("region_id", pa.string()),
        ("region_name", pa.string()),
    ]
)

# Sorted by (ba_id, gf_id or ""): Rubble, Encrusting, Massive, Branching; the name order differs.
RUBBLE = ("aaa", "Rubble", None, None)
ENCRUSTING = ("bbb", "Hard coral", "g2", "Encrusting")
MASSIVE = ("bbb", "Hard coral", "g5", "Massive")
BRANCHING = ("bbb", "Hard coral", "g9", "Branching")

MERMAID_TAXONOMY = TaxonomyTables(
    benthic_attributes=pa.table(
        {
            "id": ["aaa", "bbb", "a", "b", "c", "d"],
            "name": ["Rubble", "Hard coral", "A", "B", "C", "D"],
            "parent_id": [None] * 6,
        }
    ),
    growth_forms=pa.table(
        {
            "id": ["g2", "g3", "g5", "g9"],
            "name": ["Encrusting", "Massive", "Massive", "Branching"],
        }
    ),
)


def ann(
    image_id: str,
    point_id: str,
    row: int,
    col: int,
    label: tuple[str, str, str | None, str | None] = RUBBLE,
    *,
    updated_on: datetime = BEFORE,
    region: tuple[str, str] = ("r1", "Caribbean"),
) -> dict[str, Any]:
    """One annotation row of the confirmed-annotations parquet."""
    ba_id, ba_name, gf_id, gf_name = label
    return {
        "id": f"ann-{point_id}",
        "image_id": image_id,
        "point_id": point_id,
        "row": row,
        "col": col,
        "benthic_attribute_id": ba_id,
        "benthic_attribute_name": ba_name,
        "growth_form_id": gf_id,
        "growth_form_name": gf_name,
        "updated_on": updated_on,
        "region_id": region[0],
        "region_name": region[1],
    }


def parquet_bytes(rows: list[dict[str, Any]]) -> bytes:
    """The annotations parquet of ``rows``."""
    sink = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(rows, schema=_ANNOTATION_SCHEMA), sink)
    return sink.getvalue()


def seed(fake: FakeS3, rows: list[dict[str, Any]], images: dict[str, bytes]) -> None:
    """Seed the annotations and the source images."""
    fake.put(SRC_BUCKET, PARQUET_KEY, parquet_bytes(rows))
    for image_id, data in images.items():
        fake.put(SRC_BUCKET, f"mermaid/{image_id}.png", data)


def source_image_gets(fake: FakeS3) -> list[tuple[str, str, str, dict[str, Any]]]:
    """The GETs of source images, the annotations parquet aside."""
    return [c for c in fake.ops("get") if c[1] == SRC_BUCKET and c[2] != PARQUET_KEY]


def publish_taxonomy(s3: FakeS3, base: Path, version: str, tables: TaxonomyTables) -> str:
    """Stage ``tables`` as ``mermaid-benthic`` at ``version``, copy it into ``s3``; return its sha256."""
    stage_dir = base / f"taxonomy-{version}"
    _, sha = stage_taxonomy(
        stage_dir,
        bucket=DATASET_BUCKET,
        name="mermaid-benthic",
        version=version,
        tables=tables,
        etl_package="segdata-etl",
        etl_command="segdata taxonomy",
        source=SourceInfo(type="mermaid-api", uri="https://api.test", revision="r1"),
        repo=Publishable(git=CLEAN_GIT, uv_lock_sha256="0" * 64),
    )
    root = stage_dir / DATASET_BUCKET
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        s3.put(DATASET_BUCKET, path.relative_to(root).as_posix(), path.read_bytes())
    return sha
