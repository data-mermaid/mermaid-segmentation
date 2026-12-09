"""Wire the CoralNet build: per stage, the local write, then the check, then the upload."""

from __future__ import annotations

from kedro.pipeline import Node, Pipeline, node

from segdata_etl import io_nodes

from . import nodes

PARAMS = {
    "params:version_tag",
    "params:source_ids",
    "params:output_dir",
    "params:overwrite",
    "params:workers",
}


def _resolve_run() -> Node:
    """Resolve the run; each stage does, so ``--namespaces=coralnet_build.images`` runs alone."""
    return node(
        nodes.resolve_run,
        [
            "params:version_tag",
            "params:source_ids",
            "params:output_dir",
            "params:overwrite",
            "params:workers",
            "default_version_tag",
        ],
        "run",
    )


def _upload(files: str) -> list[Node]:
    """Plan the upload of ``files``, refuse existing keys, then upload."""
    return [
        node(nodes.upload_plan, ["run", files], "upload_plan"),
        node(io_nodes.existing_keys, ["s3_client", "scrape", "upload_plan"], "existing_keys"),
        node(
            nodes.refuse_existing,
            ["existing_keys", "run", "scrape", "upload_plan"],
            "checked_upload_plan",
        ),
        node(io_nodes.upload_files, ["s3_client", "scrape", "checked_upload_plan"], "uploaded"),
    ]


def _annotations() -> Pipeline:
    return Pipeline(
        [
            _resolve_run(),
            node(io_nodes.coralnet_source_ids, ["s3_client", "scrape", "run"], "source_ids"),
            node(
                nodes.split_rejected,
                ["source_ids", "known_exclusions"],
                ["build_ids", "rejected_ids"],
            ),
            node(
                io_nodes.build_coralnet_annotations,
                ["scrape", "run", "build_ids"],
                "annotations_build",
            ),
            node(io_nodes.write_coralnet_annotations, ["run", "annotations_build"], "written"),
            node(
                nodes.check_annotations,
                ["annotations_build", "rejected_ids", "known_exclusions", "scrape", "written"],
                "checked_files",
            ),
            *_upload("checked_files"),
            node(nodes.annotations_parquet, ["run", "uploaded"], "checked_annotations"),
        ],
        namespace="annotations",
        inputs={"s3_client", "scrape", "default_version_tag", "known_exclusions"},
        outputs={"checked_annotations"},
        parameters=PARAMS,
    )


def _images() -> Pipeline:
    return Pipeline(
        [
            _resolve_run(),
            node(
                io_nodes.build_coralnet_images,
                ["scrape", "run", "checked_annotations"],
                "images_table",
            ),
            node(io_nodes.write_coralnet_images, ["run", "images_table"], "written"),
            node(
                nodes.accounting_sources,
                "images_table",
                ["marker_sources", "missing_sources"],
            ),
            node(
                io_nodes.read_image_accounting,
                ["s3_client", "scrape", "run", "marker_sources", "missing_sources"],
                ["skipped_images", "pooled_images"],
            ),
            node(
                nodes.check_images,
                ["images_table", "skipped_images", "pooled_images", "written"],
                "checked_files",
            ),
            *_upload("checked_files"),
        ],
        namespace="images",
        inputs={"s3_client", "scrape", "default_version_tag", "checked_annotations"},
        parameters=PARAMS,
    )


def create_pipeline() -> Pipeline:
    """Return the pipeline that builds, checks and uploads the annotations, then the images."""
    return Pipeline(
        [_annotations(), _images()],
        namespace="coralnet_build",
        inputs={"s3_client"},
        parameters=PARAMS,
    )
