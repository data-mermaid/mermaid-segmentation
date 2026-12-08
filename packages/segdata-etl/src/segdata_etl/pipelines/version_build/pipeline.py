"""Wire the version build: the selection checks, the pool reads, the resolve and the staging."""

from __future__ import annotations

from kedro.pipeline import Pipeline, node

from segdata_etl import io_nodes
from segdata_etl.pool.build import require_parts, resolve_version

from . import nodes


def create_pipeline() -> Pipeline:
    """Return the pipeline that stages the dataset version a committed selection resolves."""
    return Pipeline(
        [
            node(
                nodes.check_inputs,
                ["repo", "version_selection"],
                ["checked_repo", "checked_selection", "selection_config"],
            ),
            node(nodes.record, ["checked_repo", "checked_selection"], "selection_record"),
            node(nodes.excluded, "checked_selection", "excluded_groups"),
            node(
                io_nodes.resolve_parts,
                [
                    "checked_repo",
                    "selection_record",
                    "s3_client",
                    "selection_config",
                    "excluded_groups",
                ],
                "part_refs",
            ),
            node(require_parts, ["selection_config", "part_refs"], "selected_refs"),
            node(
                io_nodes.resolve_registry,
                ["checked_repo", "selection_record", "s3_client", "selection_config"],
                "labels_ref",
            ),
            node(
                io_nodes.read_pool,
                [
                    "checked_repo",
                    "s3_client",
                    "params:stage_dir",
                    "params:cache_dir",
                    "selection_config",
                    "selected_refs",
                    "labels_ref",
                ],
                ["pool_parts", "label_registry"],
            ),
            node(
                io_nodes.taxonomy_ids,
                ["checked_repo", "s3_client", "params:cache_dir", "selection_config"],
                "taxonomy_ids",
            ),
            node(
                resolve_version,
                ["selection_config", "pool_parts", "label_registry", "selected_refs"],
                "resolved_version",
            ),
            node(
                nodes.curate_version, ["resolved_version", "checked_selection"], "curated_version"
            ),
            node(
                nodes.map_labels,
                ["curated_version", "checked_selection", "selection_record", "taxonomy_ids"],
                "mapped_version",
            ),
            node(
                nodes.version_plan,
                {
                    "cfg": "selection_config",
                    "selection_record": "selection_record",
                    "resolved": "mapped_version",
                    "refs": "selected_refs",
                    "labels_ref": "labels_ref",
                    "repo": "checked_repo",
                    "run_command": "run_command",
                },
                "staged_version",
            ),
        ]
    )
