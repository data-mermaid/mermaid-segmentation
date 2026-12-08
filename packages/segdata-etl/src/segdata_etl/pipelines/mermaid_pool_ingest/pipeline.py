"""Wire the MERMAID pool ingest: the annotations, a probe, the shared keying, a staging pass."""

from __future__ import annotations

from typing import Any

from kedro.pipeline import Pipeline, node

from segdata_etl import io_nodes
from segdata_etl.datasets import mermaid
from segdata_etl.pipelines import pool_keying
from segdata_etl.pipelines.external_pool_ingest.nodes import plan_staging, refuse_emptied

from . import nodes

# Datasets every pool ingest shares, left out of the ``mermaid`` namespace.
SHARED_INPUTS = {"repo", "taxonomy", "s3_client", "run_command", "clock"}
PARAMETERS = {
    "params:workers",
    "params:cache_dir",
    "params:annotation_date_cutoff",
}


def _head_image_store(client: Any, keys: list[str]) -> dict[str, tuple[int, str] | None]:
    return io_nodes.head_image_store(client, mermaid.IMAGE_PREFIX, keys)


def create_pipeline() -> Pipeline:
    """Return the pipeline that stages the MERMAID label registry and its ``mermaid`` part."""
    return Pipeline(
        [
            node(
                nodes.check_inputs,
                ["repo", "taxonomy", "annotations", "params:annotation_date_cutoff"],
                ["checked_repo", "kept_annotations", "n_after_cutoff"],
            ),
            node(nodes.regions, "kept_annotations", "regions"),
            node(nodes.pool_rows, ["checked_repo", "pool_state"], "pool_rows"),
            node(
                io_nodes.probe_mermaid_images,
                ["s3_client", "regions", "pool_rows", "params:workers"],
                "probe_outcomes",
            ),
            node(nodes.split_outcomes, ["probe_outcomes", "pool_state"], ["reused", "probed"]),
            node(pool_keying.stored_keys_to_check, ["probed", "pool_state"], "stored_keys"),
            node(_head_image_store, ["s3_client", "stored_keys"], "stored_heads"),
            node(
                nodes.assign_keys,
                ["probed", "pool_state", "stored_heads"],
                ["keyed_rows", "pooled_keys"],
            ),
            node(
                io_nodes.registry_taxonomy,
                ["checked_repo", "s3_client", "pool_state", "params:cache_dir"],
                "registry_taxonomy",
            ),
            node(
                nodes.number_labels,
                [
                    "kept_annotations",
                    "probe_outcomes",
                    "pool_state",
                    "registry_taxonomy",
                    "taxonomy",
                ],
                ["labelled", "labels"],
            ),
            node(
                nodes.staging_request,
                {
                    "outcomes": "probe_outcomes",
                    "reused": "reused",
                    "keyed": "keyed_rows",
                    "pooled": "pooled_keys",
                    "state": "pool_state",
                    "annotations": "kept_annotations",
                    "n_after_cutoff": "n_after_cutoff",
                    "labelled": "labelled",
                    "registry": "labels",
                    "source": "annotations",
                    "cutoff": "params:annotation_date_cutoff",
                    "taxonomy": "taxonomy",
                    "repo": "checked_repo",
                    "run_command": "run_command",
                },
                "staging_request",
            ),
            node(plan_staging, ["staging_request", "pool_state", "clock"], "staged_ingest"),
            node(nodes.log_jpg_ids, "probe_outcomes", None),
            node(refuse_emptied, "staged_ingest", None),
        ],
        namespace=mermaid.FAMILY,
        inputs=SHARED_INPUTS,
        parameters=PARAMETERS,
    )
