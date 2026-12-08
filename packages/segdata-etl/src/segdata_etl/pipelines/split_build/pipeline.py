"""Wire the CoralNet split build: catalog reads, four pure nodes, one save."""

from __future__ import annotations

from kedro.pipeline import Pipeline, node

from . import nodes


def create_pipeline() -> Pipeline:
    """Return the pipeline that builds the CoralNet split into ``out_dir``."""
    return Pipeline(
        [
            node(
                nodes.check_inputs,
                [
                    "coralnet_tables",
                    "coralnet_raw_tables",
                    "exclude_sources",
                    "git_state",
                    "split_input_digests",
                ],
                [
                    "split_universe",
                    "split_images_per_source",
                    "split_raw_keys",
                    "checked_git_state",
                    "checked_input_digests",
                ],
            ),
            node(
                nodes.count_classes,
                ["coralnet_tables", "taxonomy", "training_config"],
                ["split_class_counts", "split_classes"],
            ),
            node(
                nodes.build,
                {
                    "sources": "split_universe",
                    "n_images": "split_images_per_source",
                    "counts": "split_class_counts",
                    "subset": "split_classes",
                    "raw_keys": "split_raw_keys",
                    "near_labels": "near_dup_labels",
                    "metadata": "source_metadata",
                    "test_sources": "test_sources",
                    "excluded": "exclude_sources",
                    "split_params": "params:split_params",
                },
                ["split_table", "split_summary", "split_class_distribution"],
            ),
            node(
                nodes.split_meta,
                {
                    "split_table": "split_table",
                    "summary": "split_summary",
                    "class_distribution": "split_class_distribution",
                    "coralnet": "coralnet_tables",
                    "coralnet_raw": "coralnet_raw_tables",
                    "taxonomy": "taxonomy",
                    "inputs": "checked_input_digests",
                    "excluded": "exclude_sources",
                    "split_params": "params:split_params",
                    "git": "checked_git_state",
                },
                "split_outputs",
            ),
        ]
    )
