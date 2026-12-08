"""Wire an external pool ingest: catalog reads, the family's prepare node, a shared tail, one save."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from kedro.pipeline import Pipeline, node

from segdata_etl import io_nodes
from segdata_etl.datasets import benthos_yuval, pacific_labeled_corals
from segdata_spec.layout import image_prefix

from . import nodes

Kind = Literal["points", "dense"]
# Each family's kind and prepare node. A points node returns the points and the images; a dense
# node returns each tile's listed labels, the label ids a mask may hold, and the tiles.
FAMILIES: dict[str, tuple[Kind, Callable[..., Any]]] = {
    "catlin_seaview": ("points", nodes.catlin_points_and_images),
    "moorea_labeled_corals": ("points", nodes.moorea_points_and_images),
    "pacific_labeled_corals": ("points", pacific_labeled_corals.build_points_and_images),
    "benthos_yuval": ("dense", benthos_yuval.build_tiles_and_images),
}
# Datasets every family shares, left out of the family's namespace.
SHARED_INPUTS = {"repo", "taxonomy", "s3_client", "run_command", "clock"}


def _head_store(family: str) -> Callable[[Any, list[str]], dict[str, tuple[int, str] | None]]:
    def head_image_store(client: Any, keys: list[str]) -> dict[str, tuple[int, str] | None]:
        return io_nodes.head_image_store(client, image_prefix(family), keys)

    return head_image_store


def _staging_request(family: str, kind: Kind) -> Callable[..., Any]:
    def staging_request(**inputs: Any) -> Any:
        return nodes.staging_request(family=family, kind=kind, **inputs)

    return staging_request


def _points_tail() -> list[Any]:
    """Drop unreadable images and out-of-bounds points."""
    return [
        node(
            nodes.drop_unusable,
            ["annotated_points", "ingested_images", "probe_outcomes"],
            ["points", "probe", "dropped"],
        ),
    ]


def _dense_tail() -> list[Any]:
    """Drop unreadable tiles, read and check each kept tile's mask, and add its mask columns."""
    return [
        node(
            nodes.drop_unreadable,
            ["ingested_images", "probe_outcomes"],
            ["unmasked_probe", "readable_images", "dropped"],
        ),
        node(
            io_nodes.read_masks,
            ["s3_client", "ingested", "readable_images", "params:workers"],
            "masks",
        ),
        node(
            nodes.mask_label_counts,
            ["unmasked_probe", "masks", "tile_labels", "label_ids"],
            "label_counts",
        ),
        node(nodes.with_mask_columns, ["unmasked_probe", "masks"], "probe"),
    ]


def create_pipeline(family: str) -> Pipeline:
    """Return the pipeline that stages ``family``'s label registry and one part per group."""
    kind, prepare = FAMILIES[family]
    prepared = (
        ["annotated_points", "ingested_images"]
        if kind == "points"
        else ["tile_labels", "label_ids", "ingested_images"]
    )
    tables = (
        {"points": "points"}
        if kind == "points"
        else {"label_counts": "label_counts", "masks": "masks"}
    )
    return Pipeline(
        [
            node(
                nodes.build_labels,
                ["repo", "ingested", "curated", "taxonomy"],
                ["labels", "checked_repo"],
            ),
            node(prepare, ["ingested", "labels"], prepared),
            node(
                io_nodes.probe_ingested_images,
                ["s3_client", "ingested", "ingested_images", "params:workers"],
                "probe_outcomes",
            ),
            *(_points_tail() if kind == "points" else _dense_tail()),
            node(nodes.stored_keys_to_check, ["probe", "pool_state"], "stored_keys"),
            node(_head_store(family), ["s3_client", "stored_keys"], "stored_heads"),
            node(
                nodes.assign_keys,
                ["probe", "pool_state", "stored_heads"],
                ["keyed_rows", "pooled_keys"],
            ),
            node(
                _staging_request(family, kind),
                {
                    "rows": "keyed_rows",
                    "pooled": "pooled_keys",
                    "dropped": "dropped",
                    "probe": "probe",
                    "ingested": "ingested",
                    "labels": "labels",
                    "curated": "curated",
                    "taxonomy": "taxonomy",
                    "repo": "checked_repo",
                    "run_command": "run_command",
                    **tables,
                },
                "staging_request",
            ),
            node(nodes.plan_staging, ["staging_request", "pool_state", "clock"], "staged_ingest"),
            node(nodes.refuse_emptied, "staged_ingest", None),
        ],
        namespace=family,
        inputs=SHARED_INPUTS,
        parameters={"params:workers"},
    )
