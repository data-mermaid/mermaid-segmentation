"""Resolve a selection's pool parts and label registry into a schema_version 3 version's tables.

The parts are read from the stage dir, else fetched into the cache. A selection with ``curate``
then applies its annotation overrides and image blacklist, and a ``mapped`` selection maps the
registry's labels by its label-mapping snapshot onto its pinned taxonomy. Every image key is
pooled, so the version stages no copy or upload plan.
"""

from __future__ import annotations

import io
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from segdata_etl.datasets.coralnet.curate.build import curate_frames
from segdata_etl.label_maps.coralnet_api import (
    CoralNetLabelMappings,
    api_labels,
)
from segdata_etl.pool.fetch import fetch_pool_objects
from segdata_etl.pool.selection import (
    SelectionConfig,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import SchemaValidationError
from segdata_spec.layout import (
    pool_labels_prefix,
    pool_part_prefix,
)
from segdata_spec.manifest import (
    ImageStore,
    IngestRef,
    LabelMapping,
    Pin,
)
from segdata_spec.pool import (
    IngestPart,
    LabelRegistry,
    read_part,
    read_registry,
    resolve_label_counts,
    resolve_tables,
)
from segdata_spec.read import open_taxonomy
from segdata_spec.schema import LABELS_TABLE, DatasetTables, count_labels
from segdata_spec.sync import require_published_taxonomy, sync_tables


def _read_parquet(data: bytes) -> pa.Table:
    return pq.read_table(io.BytesIO(data))


@dataclass(frozen=True)
class ResolvedVersion:
    """A selection's resolved tables, with what the manifest records about its parts."""

    tables: DatasetTables
    image_store: ImageStore
    dropped: dict[str, int]
    label_mapping: LabelMapping | None


# A pool part's ``ingest.json`` and its tables by file name.
PoolPart = tuple[IngestPart, dict[str, pa.Table]]


def _registry_drops(registry: LabelRegistry, refs: Sequence[IngestRef]) -> dict[str, int]:
    """Return the drops ``registry`` records when ``refs`` are exactly the parts it was staged with.

    A registry that records no parts, or whose parts differ from ``refs`` by group or ingest_id,
    gives {}. Otherwise the seed's dropped counts when it has a seed, else its own ``dropped``.
    """
    if registry.parts is None or registry.parts != {ref.group: ref.ingest_id for ref in refs}:
        return {}
    if registry.seed is not None:
        return registry.seed.dropped
    # `stage_ingest` records `dropped` with `parts`, and a registry without a seed has no other source.
    assert registry.dropped is not None
    return registry.dropped


def _check_registry_taxonomy(cfg: SelectionConfig, registry: LabelRegistry) -> None:
    """Refuse an identity selection whose taxonomy differs from its registry's.

    A registry that records no taxonomy is not checked.

    Raises:
        ValueError: Both name a taxonomy and the pins differ.
    """
    if (
        cfg.label_mode == "identity"
        and registry.taxonomy is not None
        and registry.taxonomy != cfg.taxonomy
    ):
        selected = "none" if cfg.taxonomy is None else cfg.taxonomy.model_dump_json()
        raise ValueError(
            f"label registry {registry.ingest_id} pins taxonomy "
            f"{registry.taxonomy.model_dump_json()}; the identity selection pins {selected}"
        )


def require_parts(cfg: SelectionConfig, refs: Sequence[IngestRef]) -> list[IngestRef]:
    """Return ``refs``, refused when the selection resolves no part.

    Raises:
        SchemaValidationError: ``refs`` is empty.
    """
    if not refs:
        raise SchemaValidationError(f"selection for {cfg.dataset} resolves no pool part")
    return list(refs)


def read_pool_parts(
    client: Any,
    stage_dir: Path,
    cache_dir: Path,
    family: str,
    refs: Sequence[IngestRef],
    labels_ref: tuple[str, str],
) -> tuple[list[PoolPart], tuple[LabelRegistry, pa.Table]]:
    """Fetch the parts and the registry, reading the stage dir first, then read them.

    Returns:
        Each part with its tables, in ``refs`` order, and the registry with its labels table.

    Raises:
        PinMismatch: A part's or the registry's ``ingest.json`` differs from its ref.
        ChecksumMismatch: A part or registry file differs from its ``ingest.json`` entry.
    """
    dirs = (stage_dir, cache_dir)
    for ref in refs:
        prefix = pool_part_prefix(family, ref.group, ref.ingest_id)
        fetch_pool_objects(client, stage_dir, cache_dir, prefix, ref.sha256)
    labels_id, labels_sha = labels_ref
    fetch_pool_objects(
        client, stage_dir, cache_dir, pool_labels_prefix(family, labels_id), labels_sha
    )
    read = [read_part(dirs, DATASET_BUCKET, family, ref) for ref in refs]
    parts = [(part, {n: _read_parquet(b) for n, b in blobs.items()}) for part, blobs in read]
    registry, registry_blobs = read_registry(dirs, DATASET_BUCKET, family, labels_id, labels_sha)
    return parts, (registry, _read_parquet(registry_blobs[LABELS_TABLE]))


def resolve_version(
    cfg: SelectionConfig,
    parts: Sequence[PoolPart],
    registry: tuple[LabelRegistry, pa.Table],
    refs: Sequence[IngestRef],
) -> ResolvedVersion:
    """Resolve the version's tables from its read parts and its registry with its labels.

    A points version counts its labels from its points; a dense version takes its parts' counts.
    The version's dropped counts sum its parts', plus the registry's when the selected parts are
    exactly the parts the registry was staged with.

    Raises:
        SchemaValidationError: The parts disagree, or the tables fail their schema.
        ValueError: An identity selection's taxonomy differs from its registry's.
    """
    record, labels_table = registry
    _check_registry_taxonomy(cfg, record)
    images, points, labels = resolve_tables(parts, labels_table, cfg.kind)
    if cfg.kind == "dense":
        label_counts = resolve_label_counts(parts)
    else:
        assert points is not None
        label_counts = count_labels(points)
    dropped = Counter(_registry_drops(record, refs))
    for part, _ in parts:
        dropped.update(part.stats.dropped)
    return ResolvedVersion(
        tables=DatasetTables(
            images=images, points=points, labels=labels, label_counts=label_counts
        ),
        image_store=parts[0][0].image_store,
        dropped=dict(sorted(dropped.items())),
        label_mapping=record.label_mapping,
    )


def curated(
    resolved: ResolvedVersion, overrides: pd.DataFrame, blacklist_ids: set[str]
) -> ResolvedVersion:
    """Apply ``overrides`` and drop the ``blacklist_ids`` images; the version's drops are the curation's.

    Raises:
        ValueError: An overridden image has a suffixed key.
        SchemaValidationError: The resolved tables hold no points table.
    """
    points = resolved.tables.points
    if points is None:
        raise SchemaValidationError("a curated selection resolved no points table")
    images = resolved.tables.images.to_pandas()
    overridden = images[images["image_id"].isin(set(overrides["image_id"].astype(str)))]
    suffixed = sorted(k for k in overridden["key"] if "~" in PurePosixPath(k).stem)
    if suffixed:
        raise ValueError(f"overrides name images whose bytes changed since: {suffixed}")
    curated = curate_frames(images, points.to_pandas(), overrides, blacklist_ids)
    return replace(
        resolved,
        tables=replace(
            resolved.tables,
            images=curated.images,
            points=curated.points,
            label_counts=curated.label_counts,
        ),
        dropped=dict(sorted(curated.dropped.items())),
    )


def mapped(
    resolved: ResolvedVersion,
    mappings: CoralNetLabelMappings,
    taxonomy_ids: tuple[set[str], set[str]],
    path: str,
    git_ref: str,
) -> ResolvedVersion:
    """Map the resolved labels by ``mappings``, recording the snapshot's path and commit.

    Args:
        resolved: The resolved tables, whose labels are the registry's.
        mappings: The label-mapping snapshot's rows.
        taxonomy_ids: The pinned taxonomy's benthic attribute ids and growth form ids.
        path: The snapshot's repo-relative path.
        git_ref: The commit the snapshot is read at.

    Raises:
        ValueError: A mapped benthic attribute or growth form is absent from the taxonomy.
    """
    names = resolved.tables.labels.select(["label_id", "name"]).to_pylist()
    id2name = {row["label_id"]: row["name"] or None for row in names}
    labels, mapping = api_labels(id2name, mappings, *taxonomy_ids)
    return replace(
        resolved,
        tables=replace(resolved.tables, labels=labels),
        label_mapping=mapping.model_copy(update={"path": path, "git_ref": git_ref}),
    )


def pinned_taxonomy_ids(client: Any, cache_dir: Path, pin: Pin) -> tuple[set[str], set[str]]:
    """Sync the pinned taxonomy into ``cache_dir``; return its benthic attribute and growth form ids.

    Raises:
        PublishRefused: The taxonomy pin is not published.
    """
    require_published_taxonomy(client, DATASET_BUCKET, pin)
    sync_tables(client, {}, cache_dir, bucket=DATASET_BUCKET, taxonomy=pin)
    taxonomy = open_taxonomy(cache_dir, DATASET_BUCKET, pin)
    return (
        set(taxonomy.benthic_attributes.column("id").to_pylist()),
        set(taxonomy.growth_forms.column("id").to_pylist()),
    )
