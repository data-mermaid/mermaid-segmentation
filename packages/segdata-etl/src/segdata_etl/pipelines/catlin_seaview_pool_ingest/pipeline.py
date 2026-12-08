"""Wire the ``catlin_seaview`` pool ingest: catalog reads, pure nodes, two thin IO nodes, one save."""

from __future__ import annotations

from kedro.pipeline import Pipeline, node

from segdata_etl import io_nodes

from . import nodes


def _head_catlin_store(client: object, keys: list[str]) -> dict[str, tuple[int, str] | None]:
    return io_nodes.head_image_store(client, nodes.IMAGE_PREFIX, keys)


def create_pipeline() -> Pipeline:
    """Return the pipeline that stages the ``catlin_seaview`` registry and one part per region."""
    return Pipeline(
        [
            node(
                nodes.build_labels,
                ["ingested", "curated", "taxonomy", "repo"],
                ["labels", "checked_repo"],
            ),
            node(
                nodes.build_points_and_images,
                ["ingested", "labels"],
                ["annotated_points", "ingested_images"],
            ),
            node(
                io_nodes.probe_ingested_images,
                ["s3_client", "ingested", "ingested_images", "params:workers"],
                "probe_outcomes",
            ),
            node(
                nodes.drop_unusable,
                ["annotated_points", "ingested_images", "probe_outcomes"],
                ["points", "probe", "dropped"],
            ),
            node(nodes.stored_keys_to_check, ["probe", "pool_state"], "stored_keys"),
            node(_head_catlin_store, ["s3_client", "stored_keys"], "stored_heads"),
            node(
                nodes.assign_keys,
                ["probe", "pool_state", "stored_heads"],
                ["keyed_rows", "pooled_keys"],
            ),
            node(
                nodes.staging_request,
                {
                    "rows": "keyed_rows",
                    "pooled": "pooled_keys",
                    "points": "points",
                    "dropped": "dropped",
                    "probe": "probe",
                    "ingested": "ingested",
                    "labels": "labels",
                    "curated": "curated",
                    "taxonomy": "taxonomy",
                    "repo": "checked_repo",
                    "run_command": "run_command",
                },
                "staged_ingest",
            ),
            node(nodes.refuse_emptied, "staged_ingest", None),
        ]
    )
