"""Wire the CoralNet mapping snapshot: the API read, the serialisation and the write."""

from __future__ import annotations

from kedro.pipeline import Pipeline, node

from . import nodes


def create_pipeline() -> Pipeline:
    """Return the pipeline that writes the live CoralNet label mappings as a snapshot JSON."""
    return Pipeline(
        [
            node(nodes.snapshot_json, "label_mappings_api", "label_mappings_snapshot"),
        ],
        namespace="coralnet",
    )
