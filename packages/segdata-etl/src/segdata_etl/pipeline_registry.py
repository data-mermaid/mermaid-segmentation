"""The Kedro pipelines ``kedro run --pipelines`` can name."""

from __future__ import annotations

from kedro.pipeline import Pipeline

from segdata_etl.pipelines.catlin_seaview_pool_ingest.pipeline import create_pipeline


def register_pipelines() -> dict[str, Pipeline]:
    """Register each pipeline by name; ``__default__`` is empty, so a run always names one."""
    return {
        "catlin_seaview_pool_ingest": create_pipeline(),
        "__default__": Pipeline([]),
    }
