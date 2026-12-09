"""Wire the CoralNet pool ingest: the build run, its markers, the snapshot and one streaming stage."""

from __future__ import annotations

from typing import Any

from kedro.pipeline import Pipeline, node

from segdata_etl import io_nodes
from segdata_etl.datasets.coralnet.ingest import FAMILY
from segdata_etl.pipelines.external_pool_ingest.nodes import refuse_emptied
from segdata_etl.pool.stage import FamilySnapshot
from segdata_spec.git import Publishable

from . import nodes

# Datasets every pool ingest shares, left out of the ``coralnet`` namespace.
SHARED_INPUTS = {"repo", "s3_client", "run_command"}
PARAMETERS = {
    "params:build_run",
    "params:source_ids",
    "params:workers",
    "params:stage_dir",
    "params:cache_dir",
}


def _family_snapshot(
    checked_repo: Publishable,
    revisions: dict[int, str],
    client: Any,
    stage_dir: str | None,
    cache_dir: str,
) -> FamilySnapshot:
    """``revisions`` is only a dependency: the family is read after the markers are checked."""
    return io_nodes.seed_snapshot(checked_repo, client, stage_dir, cache_dir, FAMILY)


def create_pipeline() -> Pipeline:
    """Return the pipeline that stages the CoralNet label registry and a part per changed source."""
    return Pipeline(
        [
            node(
                nodes.check_inputs,
                ["repo", "params:build_run", "params:source_ids", "params:workers"],
                ["checked_repo", "run"],
            ),
            node(io_nodes.read_build, ["s3_client", "scrape", "run"], "build"),
            node(nodes.build_source_ids, "build", "source_ids"),
            node(
                io_nodes.read_coralnet_markers,
                ["s3_client", "scrape", "source_ids", "run"],
                "markers",
            ),
            node(nodes.revisions, ["markers", "source_ids"], "revisions"),
            node(
                _family_snapshot,
                [
                    "checked_repo",
                    "revisions",
                    "s3_client",
                    "params:stage_dir",
                    "params:cache_dir",
                ],
                "snapshot",
            ),
            node(nodes.merge_registry, ["snapshot", "build"], "labels"),
            node(
                nodes.ingest_plan,
                {
                    "build": "build",
                    "scrape": "scrape",
                    "run": "run",
                    "markers": "markers",
                    "revisions": "revisions",
                    "labels": "labels",
                    "snapshot": "snapshot",
                    "stage_dir": "params:stage_dir",
                    "cache_dir": "params:cache_dir",
                    "run_command": "run_command",
                    "repo": "checked_repo",
                },
                "staged_ingest",
            ),
            node(refuse_emptied, "staged_ingest", None),
        ],
        namespace=FAMILY,
        inputs=SHARED_INPUTS,
        parameters=PARAMETERS,
    )
