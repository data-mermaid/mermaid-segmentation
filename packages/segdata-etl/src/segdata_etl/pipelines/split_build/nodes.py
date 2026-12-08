"""Pure nodes of the CoralNet split build: every check and computation, and no read or write."""

from __future__ import annotations

from typing import Any

import pandas as pd

from segdata_etl.catalog_datasets import PinnedTables, PinnedTaxonomy, SplitOutputs
from segdata_etl.splits.builder import (
    SplitParams,
    _meta,
    _with_excluded,
    build_split,
    require_same_ingests,
)
from segdata_etl.splits.inputs import (
    class_counts,
    image_keys,
    images_per_source,
    require_crc64nvme,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import GitState
from segdata_spec.taxonomy import hierarchy_from_table


def check_inputs(
    coralnet: PinnedTables,
    coralnet_raw: PinnedTables,
    excluded: set[int],
    git: GitState,
    input_digests: dict[str, dict[str, str]],
) -> tuple[list[int], pd.Series, pd.DataFrame, GitState, dict[str, dict[str, str]]]:
    """Refuse mismatched versions; return the universe, its images per source and the raw keys.

    The universe is every source of the curated version less ``excluded``. ``git`` and
    ``input_digests`` pass through: loading them as this node's inputs checks the tree and reads
    every input file before any other node runs.

    Raises:
        ValueError: The raw version is not the one the curated version was built from, or a raw
            image of a universe source has no CRC64NVME.
    """
    require_same_ingests(coralnet.version.manifest, coralnet_raw.version.manifest, coralnet_raw.pin)
    n_images = images_per_source(coralnet.version.images)
    sources = sorted(set(n_images.index) - excluded)
    raw_keys = image_keys(coralnet_raw.version.images)
    universe_keys = raw_keys[raw_keys["source_id"].isin(sources)]
    require_crc64nvme(universe_keys["source_id"], universe_keys["crc64nvme"])
    return sources, n_images, raw_keys, git, input_digests


def count_classes(
    coralnet: PinnedTables, taxonomy: PinnedTaxonomy, training_config: dict[str, Any]
) -> tuple[pd.DataFrame, set[str]]:
    """Count points per source and training class; return the counts and the training classes."""
    subset = {c.lower() for c in training_config["training"]["class_subset"]}
    version = coralnet.version
    counts = class_counts(
        version.label_counts,
        version.labels,
        version.images,
        hierarchy_from_table(taxonomy.taxonomy.benthic_attributes),
        subset,
    )
    return counts, subset


def build(
    *,
    sources: list[int],
    n_images: pd.Series,
    counts: pd.DataFrame,
    subset: set[str],
    raw_keys: pd.DataFrame,
    near_labels: pd.DataFrame,
    metadata: pd.DataFrame,
    test_sources: set[int],
    excluded: set[int],
    split_params: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame]:
    """Assign the universe to splits; list each excluded source of the version as ``excluded``.

    Returns:
        The split table, the summary and the per-class distribution.
    """
    split_table, summary, distribution = build_split(
        sources=sources,
        n_images=n_images,
        counts=counts,
        image_keys=raw_keys,
        near_labels=near_labels,
        metadata=metadata,
        test_sources=test_sources,
        subset=subset,
        params=SplitParams(**split_params),
    )
    return _with_excluded(split_table, excluded & set(n_images.index)), summary, distribution


def split_meta(
    *,
    split_table: pd.DataFrame,
    summary: dict[str, Any],
    class_distribution: pd.DataFrame,
    coralnet: PinnedTables,
    coralnet_raw: PinnedTables,
    taxonomy: PinnedTaxonomy,
    inputs: dict[str, dict[str, str]],
    excluded: set[int],
    split_params: dict[str, Any],
    git: GitState,
) -> SplitOutputs:
    """Return the split outputs with the meta recording their pins, inputs and parameters."""
    pins = {pinned.pin.name: pinned.pin for pinned in (coralnet, coralnet_raw)}
    meta = _meta(
        bucket=DATASET_BUCKET,
        pins={**pins, taxonomy.pin.name: taxonomy.pin},
        inputs=inputs,
        excluded=excluded,
        params=SplitParams(**split_params),
        summary=summary,
        git=git,
    )
    return SplitOutputs(split_table, summary, class_distribution, meta)
