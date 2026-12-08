"""Wire the republished-version comparison: two version reads, the verdicts, then the refusal."""

from __future__ import annotations

from kedro.pipeline import Pipeline, node

from . import nodes


def create_pipeline() -> Pipeline:
    """Return the pipeline that compares ``old_version`` with ``new_version`` table by table."""
    return Pipeline(
        [
            node(
                nodes.compare,
                ["republish_old_tables", "republish_new_tables"],
                ["republish_verdicts", "console"],
            ),
            node(nodes.refuse_differences, "republish_verdicts", None),
        ]
    )
