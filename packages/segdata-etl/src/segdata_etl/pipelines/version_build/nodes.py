"""Pure nodes of the version build: every decision, and no read or write."""

from __future__ import annotations

import io
from collections.abc import Sequence

import pandas as pd

from segdata_etl.catalog_datasets import LoadedSelection, VersionPlan
from segdata_etl.datasets.coralnet.known_exclusions import parse_excluded_groups
from segdata_etl.io_nodes import TaxonomyIds
from segdata_etl.label_maps.coralnet_api import parse_label_mapping_snapshot
from segdata_etl.pool.build import ResolvedVersion, curated, mapped
from segdata_etl.pool.selection import SelectionConfig, record_selection
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import Publishable
from segdata_spec.layout import pool_prefix
from segdata_spec.manifest import IngestRef, RegistryRef, Selection, SourceInfo


def check_inputs(
    repo: Publishable, selection: LoadedSelection
) -> tuple[Publishable, LoadedSelection, SelectionConfig]:
    """Pass ``repo`` and ``selection`` through, with the selection's config.

    Kedro loads the inputs in order, so an unpublishable tree is refused before the selection and
    its named files are read and checked as tracked. Every later node takes these outputs.
    """
    return repo, selection, selection.config


def record(repo: Publishable, selection: LoadedSelection) -> Selection:
    """Return the selection's manifest record at the repo's HEAD.

    Raises:
        PinMismatch: The label-mapping snapshot's bytes differ from its recorded sha256.
    """
    return record_selection(
        repo.git.sha, selection.path, selection.data, selection.files, selection.config
    )


def excluded(selection: LoadedSelection) -> set[str]:
    """Return the groups the selection's exclusions file leaves out; none without one.

    Raises:
        ValueError: The selection names an exclusions file and its family is not ``coralnet``,
            or the file is malformed.
    """
    cfg = selection.config
    if cfg.exclusions is None:
        return set()
    if cfg.family != "coralnet":
        raise ValueError(f"family {cfg.family!r} reads no exclusions file; got {cfg.exclusions}")
    return parse_excluded_groups(selection.files[cfg.exclusions])


def curate_version(resolved: ResolvedVersion, selection: LoadedSelection) -> ResolvedVersion:
    """Apply the selection's overrides and blacklist; return ``resolved`` as is without ``curate``.

    Raises:
        ValueError: An overridden image has a suffixed key.
        SchemaValidationError: The resolved tables hold no points table.
    """
    curate = selection.config.curate
    if curate is None:
        return resolved
    blacklist = pd.read_parquet(io.BytesIO(selection.files[curate.blacklist]), columns=["image_id"])
    return curated(
        resolved,
        pd.read_parquet(io.BytesIO(selection.files[curate.overrides])),
        set(blacklist["image_id"].astype(str)),
    )


def map_labels(
    resolved: ResolvedVersion,
    selection: LoadedSelection,
    selection_record: Selection,
    taxonomy: TaxonomyIds,
) -> ResolvedVersion:
    """Map the labels by the selection's snapshot; return ``resolved`` as is for identity labels.

    Raises:
        ValueError: The snapshot's records differ from its sha256, or a mapped benthic attribute
            or growth form is absent from the pinned taxonomy.
    """
    mapping = selection.config.label_mapping
    if mapping is None:
        return resolved
    assert taxonomy.ids is not None
    return mapped(
        resolved,
        parse_label_mapping_snapshot(selection.files[mapping.path], mapping.path),
        taxonomy.ids,
        mapping.path,
        selection_record.git_sha,
    )


def version_plan(
    *,
    cfg: SelectionConfig,
    selection_record: Selection,
    resolved: ResolvedVersion,
    refs: Sequence[IngestRef],
    labels_ref: tuple[str, str],
    repo: Publishable,
    run_command: str,
) -> VersionPlan:
    """Assemble what ``stage_version`` stages: the tables and their provenance."""
    return VersionPlan(
        repo=repo,
        dataset=cfg.dataset,
        kind=cfg.kind,
        tables=resolved.tables,
        image_store=resolved.image_store,
        etl_command=run_command,
        source=SourceInfo(
            type=cfg.source.type,
            uri=f"s3://{DATASET_BUCKET}/{pool_prefix(cfg.family)}",
            revision=selection_record.sha256,
            citation=cfg.source.citation,
            license=cfg.source.license,
        ),
        label_mapping=resolved.label_mapping,
        dropped=resolved.dropped,
        taxonomy=cfg.taxonomy,
        pool=cfg.family,
        ingests=list(refs),
        labels_ingest=RegistryRef(ingest_id=labels_ref[0], sha256=labels_ref[1]),
        selection=selection_record,
    )
