"""Wire the feature set attach: the version checks, the refusals, the gather and the staging."""

from __future__ import annotations

from kedro.pipeline import Pipeline, node

from segdata_etl import io_nodes

from . import nodes


def create_pipeline() -> Pipeline:
    """Return the pipeline that stages a published version's existing vectors as a feature set."""
    return Pipeline(
        [
            node(
                nodes.check_inputs,
                ["repo", "attach_version", "params:feature_family", "params:allow_missing"],
                [
                    "checked_repo",
                    "attach_family",
                    "attach_pin",
                    "attach_tables",
                    "attach_image_store",
                    "checked_allow_missing",
                ],
            ),
            node(
                io_nodes.feature_set_state,
                ["checked_repo", "s3_client", "params:stage_dir", "attach_pin", "attach_family"],
                ["set_published", "set_staged"],
            ),
            node(
                nodes.refuse_existing_set,
                [
                    "set_published",
                    "set_staged",
                    "attach_pin",
                    "attach_family",
                    "params:stage_dir",
                ],
                "new_set_family",
            ),
            node(
                io_nodes.stored_extractor,
                ["checked_repo", "s3_client", "attach_image_store", "new_set_family"],
                "stored_extractor",
            ),
            node(
                nodes.refuse_other_extractor,
                ["stored_extractor", "extractor_spec", "attach_image_store", "new_set_family"],
                "checked_extractor",
            ),
            node(
                io_nodes.gather,
                [
                    "checked_repo",
                    "s3_client",
                    "attach_tables",
                    "params:source_template",
                    "new_set_family",
                    "checked_extractor",
                    "params:workers",
                    "checked_allow_missing",
                ],
                "gathered_features",
            ),
            node(
                nodes.attach_plan,
                {
                    "gathered": "gathered_features",
                    "pin": "attach_pin",
                    "family": "new_set_family",
                    "extractor": "checked_extractor",
                    "allow_missing": "checked_allow_missing",
                    "run_command": "run_command",
                    "repo": "checked_repo",
                },
                "staged_feature_set",
            ),
        ]
    )
