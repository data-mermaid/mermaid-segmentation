"""The Kedro pipelines ``kedro run --pipelines`` can name."""

from __future__ import annotations

from kedro.pipeline import Pipeline

from segdata_etl.pipelines.coralnet_build import pipeline as coralnet_build
from segdata_etl.pipelines.coralnet_mappings_snapshot import pipeline as coralnet_mappings_snapshot
from segdata_etl.pipelines.coralnet_pool_ingest import pipeline as coralnet_pool_ingest
from segdata_etl.pipelines.external_pool_ingest import pipeline as external_pool_ingest
from segdata_etl.pipelines.features_attach import pipeline as features_attach
from segdata_etl.pipelines.hf_dense_pool_ingest import pipeline as hf_dense_pool_ingest
from segdata_etl.pipelines.mermaid_pool_ingest import pipeline as mermaid_pool_ingest
from segdata_etl.pipelines.pool_seed import pipeline as pool_seed
from segdata_etl.pipelines.raw_ingest import pipeline as raw_ingest
from segdata_etl.pipelines.split_build import pipeline as split_build
from segdata_etl.pipelines.split_leakage import pipeline as split_leakage
from segdata_etl.pipelines.verify_republish import pipeline as verify_republish
from segdata_etl.pipelines.version_build import pipeline as version_build


def register_pipelines() -> dict[str, Pipeline]:
    """Register each pipeline by name; ``__default__`` is empty, so a run always names one."""
    return {
        **{
            f"{family}_pool_ingest": external_pool_ingest.create_pipeline(family)
            for family in external_pool_ingest.FAMILIES
        },
        **{
            f"{dataset}_pool_ingest": hf_dense_pool_ingest.create_pipeline(dataset)
            for dataset in hf_dense_pool_ingest.DATASETS
        },
        **{f"{name}_raw_ingest": raw_ingest.create_pipeline(name) for name in raw_ingest.DATASETS},
        "coralnet_build": coralnet_build.create_pipeline(),
        "coralnet_mappings_snapshot": coralnet_mappings_snapshot.create_pipeline(),
        "coralnet_pool_ingest": coralnet_pool_ingest.create_pipeline(),
        "features_attach": features_attach.create_pipeline(),
        "mermaid_pool_ingest": mermaid_pool_ingest.create_pipeline(),
        "pool_seed": pool_seed.create_pipeline(),
        "split_build": split_build.create_pipeline(),
        "split_leakage": split_leakage.create_pipeline(),
        "verify_republish": verify_republish.create_pipeline(),
        "version_build": version_build.create_pipeline(),
        "__default__": Pipeline([]),
    }
