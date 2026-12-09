"""Pure nodes of the CoralNet pool ingest: the params, the revisions, the registry and the plan."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa

from segdata_etl.catalog_datasets import (
    CoralNetIngestPlan,
    CoralNetIngestRun,
    ScrapeLocation,
)
from segdata_etl.datasets.coralnet.ingest import (
    SOURCE_TYPE,
    BuildTables,
    checkpoint_dir,
)
from segdata_etl.datasets.coralnet.known_exclusions import group_of
from segdata_etl.datasets.coralnet.markers import MarkerInfo, skipped_of
from segdata_etl.pipelines.coralnet_build.nodes import parse_source_ids
from segdata_etl.pool.stage import FamilySnapshot
from segdata_spec.git import Publishable
from segdata_spec.manifest import SourceInfo
from segdata_spec.schema import LABELS_SCHEMA

# CoralNet label 2474 is named the literal string "None", which pandas read as NaN into id2name.
_NONE_NAMED_LABEL = "2474"


def check_inputs(
    repo: Publishable, build_run: Any, source_ids: Any, workers: int
) -> tuple[Publishable, CoralNetIngestRun]:
    """Check the run's params; ``repo`` passes through.

    Kedro loads the inputs in order, so an unpublishable tree is refused before any param check
    or S3 read.

    Raises:
        ValueError: ``build_run`` is not a string, None when its runtime param is not given;
            or ``source_ids`` is null, not a string, or neither ``all`` nor ids joined by ``;``.
    """
    # --params parses a run such as 20261207 as an int.
    if not isinstance(build_run, str):
        raise ValueError(
            "coralnet_pool_ingest needs `build_run`, the run under etl-outputs/coralnet/, as a "
            f"string, got {build_run!r}; quote a run that YAML reads as a number"
        )
    source = parse_source_ids(source_ids, "coralnet_pool_ingest")
    return repo, CoralNetIngestRun(build_run, source, workers)


def build_source_ids(build: BuildTables) -> list[int]:
    """Return the build's source ids, sorted."""
    return sorted(int(sid) for sid in build.images["source_id"].unique())


def revisions(markers: Mapping[int, MarkerInfo], source_ids: Sequence[int]) -> dict[int, str]:
    """Map each source id to its marker's ``completed_at``.

    Raises:
        RuntimeError: A source has no marker, or its marker has no ``completed_at``.
    """
    found = {
        sid: completed
        for sid in source_ids
        if sid in markers and (completed := markers[sid].completed_at) is not None
    }
    lacking = [sid for sid in source_ids if sid not in found]
    if lacking:
        named = ", ".join(group_of(sid) for sid in lacking)
        raise RuntimeError(f"sources {named} have no completion marker with a completed_at")
    return found


def labels_table(id2name: dict[str, Any]) -> pa.Table:
    """One identity-mapped label row per id2name entry, sorted by id."""
    rows = [
        {
            "label_id": int(label_id),
            "name": "None" if label_id == _NONE_NAMED_LABEL else value,
            "mermaid_benthic_attribute_id": None,
            "mermaid_benthic_attribute": None,
            "mermaid_growth_form": None,
            "mapping_source": "identity",
        }
        for label_id, value in sorted(id2name.items(), key=lambda item: int(item[0]))
    ]
    return pa.Table.from_pylist(rows, schema=LABELS_SCHEMA)


def merge_registry(snapshot: FamilySnapshot, build: BuildTables) -> pa.Table:
    """Return the newest registry's labels with the build's names over its ids, plus the build's new ids.

    The rows are in id order. An id the build lacks keeps its row; a family with no registry
    starts from no row.
    """
    prev = snapshot.previous_labels
    built = labels_table(build.id2name).to_pylist()
    names = {row["label_id"]: row["name"] for row in built}
    rows = (
        []
        if prev is None
        else [{**r, "name": names.get(r["label_id"], r["name"])} for r in prev.to_pylist()]
    )
    held = {row["label_id"] for row in rows}
    rows += [row for row in built if row["label_id"] not in held]
    return pa.Table.from_pylist(sorted(rows, key=lambda row: row["label_id"]), schema=LABELS_SCHEMA)


def ingest_plan(
    *,
    build: BuildTables,
    scrape: ScrapeLocation,
    run: CoralNetIngestRun,
    markers: dict[int, MarkerInfo],
    revisions: dict[int, str],
    labels: pa.Table,
    snapshot: FamilySnapshot,
    stage_dir: str,
    cache_dir: str,
    run_command: str,
    repo: Publishable,
) -> CoralNetIngestPlan:
    """Assemble what the staging step streams; the checkpoints are kept per build run and commit."""
    return CoralNetIngestPlan(
        build=build,
        scrape=scrape,
        revisions=revisions,
        skipped=skipped_of(markers),
        labels=labels,
        snapshot=snapshot,
        workers=run.workers,
        cache_dir=Path(cache_dir),
        checkpoints=checkpoint_dir(Path(stage_dir), run.build_run, repo.git.sha),
        source=SourceInfo(
            type=SOURCE_TYPE,
            uri=f"s3://{scrape.bucket}/{scrape.prefix}/",
            revision=run.build_run,
        ),
        command=run_command,
        repo=repo,
    )
