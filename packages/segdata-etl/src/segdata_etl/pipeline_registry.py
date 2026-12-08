"""The Kedro pipelines ``kedro run --pipelines`` can name."""

from __future__ import annotations

from kedro.pipeline import Pipeline

from segdata_etl.pipelines.catlin_seaview_pool_ingest import pipeline as catlin_seaview_pool_ingest
from segdata_etl.pipelines.split_build import pipeline as split_build
from segdata_etl.pipelines.split_leakage import pipeline as split_leakage
from segdata_etl.pipelines.verify_republish import pipeline as verify_republish


def register_pipelines() -> dict[str, Pipeline]:
    """Register each pipeline by name; ``__default__`` is empty, so a run always names one."""
    return {
        "catlin_seaview_pool_ingest": catlin_seaview_pool_ingest.create_pipeline(),
        "split_build": split_build.create_pipeline(),
        "split_leakage": split_leakage.create_pipeline(),
        "verify_republish": verify_republish.create_pipeline(),
        "__default__": Pipeline([]),
    }
