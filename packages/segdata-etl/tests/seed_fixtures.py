"""Fixtures for the pool seed: staged source versions, and a run of the ``pool_seed`` pipeline.

Imported as ``seed_fixtures``: pytest's default import mode puts ``tests/`` on ``sys.path``.
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from kedro_run import run_pipeline
from pool.test_stage import FAMILY, REPO, STORE, labels_table, part_tables
from s3_fake import FakeS3, crc64nvme, md5_hex
from v1_fixture import stage_v1_version

from segdata_spec import DATASET_BUCKET
from segdata_spec.manifest import ImageStore, IngestRef, LabelMapping, Pin, SourceInfo
from segdata_spec.schema import DatasetTables, count_labels

DATASET = "coralnet-raw"
OLD = "20261101-1111111"
NEW = "20261102-2222222"
MAPPING = LabelMapping(source="identity", sha256="9" * 64, n_labels=1, n_mapped=0)
VERSION_SOURCE = SourceInfo(
    type="coralnet-scrape", uri="s3://src/", revision="r1", citation="cite", license="CC0"
)


def images_table(rows: list[tuple[str, str]]) -> pa.Table:
    """Images with one ``(image_id, group)`` row each, in the order given."""
    return pa.concat_tables(
        [part_tables(group, [image_id])["images.parquet"] for image_id, group in rows]
    )


def points_table(rows: list[tuple[str, int, int, int]]) -> pa.Table:
    """Points with one ``(image_id, row, col, label_id)`` row each, in the order given."""
    image_ids, rs, cs, label_ids = (list(column) for column in zip(*rows, strict=True))
    return pa.table(
        {
            "image_id": image_ids,
            "row": pa.array(rs, pa.int32()),
            "col": pa.array(cs, pa.int32()),
            "label_id": pa.array(label_ids, pa.int32()),
            "annotator": ["default"] * len(rows),
        }
    )


def mask_bytes(image_id: str) -> bytes:
    """The bytes of image ``image_id``'s mask in the image store."""
    return f"mask {image_id}".encode()


def dense_images_table(rows: list[tuple[str, str]]) -> pa.Table:
    """Images with one ``(image_id, group)`` row each and a mask ``<image_id>_mask.png`` each."""
    images = images_table(rows)
    masks = [mask_bytes(image_id) for image_id, _ in rows]
    columns = {
        "mask_key": pa.array([f"{image_id}_mask.png" for image_id, _ in rows]),
        "mask_etag": pa.array([md5_hex(m) for m in masks]),
        "mask_size": pa.array([len(m) for m in masks], pa.int64()),
        "mask_crc64nvme": pa.array([crc64nvme(m) for m in masks]),
    }
    for name, column in columns.items():
        images = images.set_column(images.schema.get_field_index(name), name, column)
    return images


def label_counts_table(rows: list[tuple[str, int, int]]) -> pa.Table:
    """Label counts with one ``(image_id, label_id, n)`` row each, in the order given."""
    image_ids, label_ids, ns = (list(column) for column in zip(*rows, strict=True))
    return pa.table(
        {
            "image_id": image_ids,
            "label_id": pa.array(label_ids, pa.int32()),
            "n": pa.array(ns, pa.int64()),
        }
    )


def labels_of(names: dict[int, str]) -> pa.Table:
    n = len(names)
    return pa.table(
        {
            "label_id": pa.array(list(names), pa.int32()),
            "name": list(names.values()),
            "mermaid_benthic_attribute_id": pa.nulls(n, pa.string()),
            "mermaid_benthic_attribute": pa.nulls(n, pa.string()),
            "mermaid_growth_form": pa.nulls(n, pa.string()),
            "mapping_source": ["identity"] * n,
        }
    )


def stage_source(
    stage: Path,
    version: str,
    images: pa.Table,
    points: pa.Table,
    *,
    labels: pa.Table | None = None,
    store: ImageStore = STORE,
    dropped: dict[str, int] | None = None,
    label_mapping: LabelMapping = MAPPING,
) -> Pin:
    """Stage a v1 points version of ``coralnet-raw`` and return its pin."""
    _, sha = stage_v1_version(
        stage,
        bucket=DATASET_BUCKET,
        dataset=DATASET,
        version=version,
        kind="points",
        tables=DatasetTables(
            images=images,
            points=points,
            labels=labels_table() if labels is None else labels,
            label_counts=count_labels(points),
        ),
        image_store=store,
        etl_package="segdata-etl",
        etl_command="test",
        source=VERSION_SOURCE,
        label_mapping=label_mapping,
        dropped=dropped,
        repo=REPO,
    )
    return Pin(name=DATASET, version=version, manifest_sha256=sha)


TAXONOMY = Pin(name="mermaid-benthic", version="20261101-1111111", manifest_sha256="7" * 64)


def stage_dense_source(stage: Path, version: str, images: pa.Table, label_counts: pa.Table) -> Pin:
    """Stage a v1 dense version of ``coralnet-raw`` pinning ``TAXONOMY`` and return its pin."""
    _, sha = stage_v1_version(
        stage,
        bucket=DATASET_BUCKET,
        dataset=DATASET,
        version=version,
        kind="dense",
        tables=DatasetTables(images=images, labels=labels_table(), label_counts=label_counts),
        image_store=STORE,
        etl_package="segdata-etl",
        etl_command="test",
        source=VERSION_SOURCE,
        label_mapping=MAPPING,
        taxonomy=TAXONOMY,
        repo=REPO,
    )
    return Pin(name=DATASET, version=version, manifest_sha256=sha)


def run_seed(
    client: FakeS3,
    tmp_path: Path,
    pin: Pin,
    *,
    family: str | None = None,
    selection_out: str = "selection.yaml",
) -> None:
    """Run ``pool_seed`` on ``pin``, staging under ``tmp_path / "stage"`` with ``client`` as S3.

    ``selection_out`` is relative to the ``repo`` fixture's root.
    """
    params = {
        "dataset": pin.name,
        "dataset_version": pin.version,
        "manifest_sha256": pin.manifest_sha256,
        "stage_dir": str(tmp_path / "stage"),
        "cache_dir": str(tmp_path / "cache"),
        "selection_out": selection_out,
    }
    if family is not None:
        params["family"] = family
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: client)
        run_pipeline("pool_seed", params)


def pool_root(stage: Path) -> Path:
    return stage / DATASET_BUCKET / "pool" / FAMILY


def ingest_dirs(stage: Path, group: str) -> list[Path]:
    return sorted(p for p in (pool_root(stage) / group).iterdir() if p.is_dir())


def read_parquet(path: Path) -> pa.Table:
    return pq.read_table(io.BytesIO(path.read_bytes()))


def staged_ref(stage: Path, group: str, ingest_dir: Path) -> IngestRef:
    data = (ingest_dir / "ingest.json").read_bytes()
    return IngestRef(
        group=group, ingest_id=ingest_dir.name, sha256=hashlib.sha256(data).hexdigest()
    )


def publish_pool(client: FakeS3, stage: Path) -> None:
    """Put every staged pool file into ``client`` at its key, as ``promote --pool`` would."""
    root = stage / DATASET_BUCKET
    for path in sorted((root / "pool").rglob("*")):
        if path.is_file():
            client.put(DATASET_BUCKET, path.relative_to(root).as_posix(), path.read_bytes())


def staged_files(stage: Path) -> list[Path]:
    return sorted(p.relative_to(stage) for p in stage.rglob("*") if p.is_file())


def two_group_source(stage: Path) -> Pin:
    images = images_table([("c", "s1"), ("b", "s2"), ("a", "s1")])
    points = points_table([("c", 5, 5, 1), ("b", 1, 1, 1), ("a", 3, 4, 1), ("c", 1, 1, 1)])
    return stage_source(stage, OLD, images, points, dropped={"blank": 2})


def two_group_dense_source(stage: Path) -> Pin:
    images = dense_images_table([("c", "s1"), ("b", "s2"), ("a", "s1")])
    counts = label_counts_table([("a", 1, 4), ("b", 1, 2), ("c", 1, 7)])
    return stage_dense_source(stage, OLD, images, counts)
