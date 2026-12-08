"""Wire a Hugging Face dense pool ingest: a row-reading pass, the shared keying, a staging pass."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kedro.pipeline import Pipeline, node

from segdata_etl import io_nodes
from segdata_etl.catalog_datasets import DENSE_SOURCES
from segdata_etl.pipelines import pool_keying
from segdata_etl.pipelines.external_pool_ingest.nodes import plan_staging, refuse_emptied
from segdata_spec.layout import image_prefix

from . import nodes

DATASETS = tuple(DENSE_SOURCES)
# Datasets every dense dataset shares, left out of the dataset's namespace.
SHARED_INPUTS = {"repo", "taxonomy", "s3_client", "run_command", "clock"}


def _head_store(dataset: str) -> Callable[[Any, list[str]], dict[str, tuple[int, str] | None]]:
    def head_image_store(client: Any, keys: list[str]) -> dict[str, tuple[int, str] | None]:
        return io_nodes.head_image_store(client, image_prefix(dataset), keys)

    return head_image_store


def create_pipeline(dataset: str) -> Pipeline:
    """Return the pipeline that stages ``dataset``'s label registry and one dense part per group."""
    return Pipeline(
        [
            node(
                nodes.build_labels,
                ["repo", "taxonomy", "hf_shards", "hf_curated"],
                ["labels", "checked_repo", "shards"],
            ),
            node(nodes.assign_ids, "shards", "image_ids"),
            node(
                nodes.read_rows,
                ["shards", "image_ids", "labels"],
                ["rows", "label_counts", "dropped"],
            ),
            node(pool_keying.stored_keys_to_check, ["rows", "pool_state"], "stored_keys"),
            node(_head_store(dataset), ["s3_client", "stored_keys"], "stored_heads"),
            node(
                nodes.assign_keys,
                ["rows", "pool_state", "stored_heads"],
                ["keyed_rows", "pooled_keys"],
            ),
            node(nodes.shard_objects, ["shards", "keyed_rows", "pooled_keys"], "shard_objects"),
            node(
                nodes.staging_request,
                {
                    "shards": "shards",
                    "rows": "keyed_rows",
                    "objects": "shard_objects",
                    "dropped": "dropped",
                    "label_counts": "label_counts",
                    "labels": "labels",
                    "curated": "hf_curated",
                    "taxonomy": "taxonomy",
                    "repo": "checked_repo",
                    "run_command": "run_command",
                },
                "staging_request",
            ),
            node(plan_staging, ["staging_request", "pool_state", "clock"], "staging_plan"),
            node(
                nodes.shard_staging,
                ["staging_plan", "shards", "image_ids", "shard_objects"],
                "hf_staged_ingest",
            ),
            node(refuse_emptied, "hf_staged_ingest", None),
        ],
        namespace=dataset,
        inputs=SHARED_INPUTS,
    )
