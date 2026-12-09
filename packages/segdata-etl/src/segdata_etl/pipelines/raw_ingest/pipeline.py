"""Wire a raw ingest: check the params, preflight, read, build, upload, then write the release."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from kedro.pipeline import Pipeline, node

from segdata_etl import io_nodes
from segdata_etl.catalog_datasets import RawIngestRun, RawRelease
from segdata_etl.common.manifest import RawIngestSpec
from segdata_etl.common.release import RawBuild, S3Target, UploadBatch
from segdata_etl.ingest import (
    benthos_yuval,
    catlin_seaview,
    moorea_labeled_corals,
    pacific_labeled_corals,
)

from . import nodes

# Each dataset's spec, by the name of its ``<name>_raw_ingest`` pipeline and namespace.
DATASETS: dict[str, RawIngestSpec] = {
    spec.name: spec
    for spec in (
        catlin_seaview.SPEC,
        moorea_labeled_corals.SPEC,
        pacific_labeled_corals.SPEC,
        benthos_yuval.SPEC,
    )
}
# The params every raw ingest reads; a spec's ``read_params`` add to them.
PARAMETERS = {
    "params:data_dir",
    "params:overwrite",
    "params:skip_existing",
    "params:workers",
}


def _preflight(spec: RawIngestSpec) -> Callable[[Any, S3Target, RawIngestRun], RawIngestRun]:
    def preflight(client: Any, target: S3Target, run: RawIngestRun) -> RawIngestRun:
        return io_nodes.preflight_raw_release(client, target, spec.name, run)

    return preflight


def _read(spec: RawIngestSpec) -> Callable[..., Any]:
    def read(run: RawIngestRun, **read_params: Any) -> Any:
        return spec.read(data_dir=run.data_dir, workers=run.workers, **read_params)

    return read


def _upload_plan(
    spec: RawIngestSpec,
) -> Callable[[RawBuild, S3Target, RawIngestRun], list[UploadBatch]]:
    def upload_plan(build: RawBuild, target: S3Target, run: RawIngestRun) -> list[UploadBatch]:
        return nodes.upload_plan(spec, build, target, run)

    return upload_plan


def _release(
    spec: RawIngestSpec,
) -> Callable[[RawBuild, dict[str, int], S3Target, RawIngestRun], RawRelease]:
    def release(
        build: RawBuild, uploaded: dict[str, int], target: S3Target, run: RawIngestRun
    ) -> RawRelease:
        return nodes.release(spec, build, uploaded, target, run)

    return release


def create_pipeline(name: str) -> Pipeline:
    """Return the pipeline that publishes ``name``'s raw release, its manifest last.

    The read takes the preflighted run and the release takes the upload counts, so nothing is
    read before the preflight and the release is written after the uploads.
    """
    spec = DATASETS[name]
    return Pipeline(
        [
            node(
                nodes.check_inputs,
                [
                    "params:data_dir",
                    "params:overwrite",
                    "params:skip_existing",
                    "params:workers",
                ],
                "run",
            ),
            node(_preflight(spec), ["s3_client", "raw_target", "run"], "cleared_run"),
            node(
                _read(spec),
                {"run": "cleared_run", **{p: f"params:{p}" for p in spec.read_params}},
                "raw",
            ),
            node(spec.build, "raw", "build"),
            node(_upload_plan(spec), ["build", "raw_target", "cleared_run"], "upload_plan"),
            node(
                io_nodes.upload_raw_files,
                ["s3_client", "raw_target", "upload_plan", "cleared_run"],
                "uploaded",
            ),
            node(
                _release(spec),
                ["build", "uploaded", "raw_target", "cleared_run"],
                "raw_release",
            ),
        ],
        namespace=name,
        inputs={"s3_client"},
        parameters=PARAMETERS | {f"params:{p}" for p in spec.read_params},
    )
