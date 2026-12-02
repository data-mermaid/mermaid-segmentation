"""Sync the dataset versions a data config pins into the local cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from mermaidseg.data.config import SyncPlan
from segdata_spec import DATASET_BUCKET
from segdata_spec.layout import resize_id
from segdata_spec.read import open_tables
from segdata_spec.resize import ResizeSpec, scaled_size
from segdata_spec.splits import coverage_checker
from segdata_spec.sync import SyncResult, sync, sync_tables


def run_sync(
    plan: SyncPlan, cache_dir: Path, client: Any, max_workers: int | None = None
) -> SyncResult:
    """Download and verify the plan's pinned versions and selected images into ``cache_dir``.

    ``client`` needs ``max_pool_connections`` of at least ``max_workers``; ``None`` takes
    ``segdata_spec.sync.sync``'s default.
    """
    return sync(
        client,
        plan.pins,
        cache_dir,
        bucket=DATASET_BUCKET,
        selection=plan.selection,
        check_split=coverage_checker(plan.split_files),
        taxonomy=plan.taxonomy,
        resize=plan.resize,
        max_workers=max_workers,
    )


def run_table_sync(plan: SyncPlan, cache_dir: Path, client: Any) -> SyncResult:
    """Download and verify the plan's manifests, tables and taxonomy into ``cache_dir``.

    No image or mask is fetched, and the split-coverage check runs as in ``run_sync``.
    """
    return sync_tables(
        client,
        plan.pins,
        cache_dir,
        bucket=DATASET_BUCKET,
        taxonomy=plan.taxonomy,
        check_split=coverage_checker(plan.split_files),
    )


# Resized bytes over the pixel-ratio estimate: about 1.03 for configs/data_config.yaml's CoralNet
# images (705.6 GB cached, 686.9 GB estimated). The margin keeps the estimate above the cache.
RESIZED_BYTES_FACTOR = 1.10


def estimate_row_bytes(row: dict[str, Any], spec: ResizeSpec | None) -> float:
    """Estimate the cached bytes of one images-table row: its image plus its mask, if any."""
    stored = row["size"] + (row["mask_size"] or 0)
    if spec is None:
        return float(stored)
    width, height = scaled_size(row["width"], row["height"], spec)
    ratio = min(1.0, (width * height) / (row["width"] * row["height"]))
    return stored * ratio * RESIZED_BYTES_FACTOR


def estimate_cache_bytes(plan: SyncPlan, cache_dir: Path) -> int:
    """Estimate the bytes the plan's selected images and masks take in the cache.

    Reads the images tables that ``run_table_sync`` cached; makes no S3 call. A resized
    dataset's bytes are its originals' bytes scaled by the pixel ratio of the resize and by
    ``RESIZED_BYTES_FACTOR``. Tables and markers are not counted.

    Raises:
        segdata_spec.errors.NotSynced: A pinned version has no sync marker in ``cache_dir``.
    """
    total = 0.0
    for name, pin in plan.pins.items():
        images = open_tables(cache_dir, DATASET_BUCKET, pin).images
        groups = plan.selection.get(name)
        if groups is not None:
            value_set = pa.array(sorted(groups), pa.string())
            images = images.filter(pc.is_in(images.column("group"), value_set=value_set))
        columns = images.select(["size", "mask_size", "width", "height"]).to_pylist()
        spec = plan.resize.get(name)
        total += sum(estimate_row_bytes(row, spec) for row in columns)
    return int(total)


def format_summary(result: SyncResult) -> str:
    """One line per dataset (name, version, resize id), then the taxonomy version.

    The resize id is ``original`` for a dataset cached without resizing. A dataset that skipped
    undecodable images ends its line with their count and ids.
    """
    lines = []
    for name, r in result.datasets.items():
        line = f"{name}: version {r.version}, resize {resize_id(r.resize)}"
        if r.skipped:
            line += f", skipped {len(r.skipped)} undecodable: {sorted(r.skipped)}"
        lines.append(line)
    assert result.taxonomy is not None  # run_sync always passes the required pin
    lines.append(f"taxonomy: version {result.taxonomy.version}")
    return "\n".join(lines)
