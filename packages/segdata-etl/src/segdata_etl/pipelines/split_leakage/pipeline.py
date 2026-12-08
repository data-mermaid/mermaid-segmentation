"""Wire the split leakage check: catalog reads, the check, its saves, then the refusal."""

from __future__ import annotations

from kedro.pipeline import Pipeline, node

from . import nodes


def create_pipeline() -> Pipeline:
    """Return the pipeline that checks ``split_file`` and fails the run on leakage."""
    return Pipeline(
        [
            node(
                nodes.check,
                ["leakage_split_table", "coralnet_tables"],
                ["leakage_report", "console"],
            ),
            node(nodes.refuse_leakage, "leakage_report", None),
        ]
    )
