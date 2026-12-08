"""What the ``pool_seed`` pipeline and its version reads share: the seed source type and ``read_version``.

``kedro run --pipelines=pool_seed`` splits a published or staged dataset version into per-group
pool parts and a label registry; the pipeline is in ``segdata_etl.pipelines.pool_seed``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import ManifestNotFound
from segdata_spec.manifest import Manifest, Pin
from segdata_spec.stage import read_version_tables
from segdata_spec.sync import sync_tables

# The source type of a part or registry that `pool_seed` stages.
SEED_SOURCE_TYPE = "segdata-seed"


def read_version(
    client: Any, stage_dir: Path, cache_dir: Path, pin: Pin, tables: Sequence[str]
) -> tuple[Manifest, dict[str, bytes]]:
    """Read a version's manifest and ``tables`` from the stage dir, else sync them into the cache.

    Raises:
        ManifestNotFound: The version is neither staged nor published.
        PinMismatch: The manifest differs from ``pin``.
        ChecksumMismatch: A table differs from its manifest entry.
    """
    dirs = (stage_dir, cache_dir)
    try:
        return read_version_tables(
            dirs, DATASET_BUCKET, pin.name, pin.version, pin.manifest_sha256, tables
        )
    except ManifestNotFound:
        sync_tables(client, {pin.name: pin}, cache_dir, bucket=DATASET_BUCKET)
    return read_version_tables(
        dirs, DATASET_BUCKET, pin.name, pin.version, pin.manifest_sha256, tables
    )
