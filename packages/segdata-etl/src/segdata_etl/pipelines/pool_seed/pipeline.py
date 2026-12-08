"""Wire the pool seed: the version checks, the pool reads, the refusals and the staging."""

from __future__ import annotations

from kedro.pipeline import Pipeline, node

from segdata_etl import io_nodes

from . import nodes


def create_pipeline() -> Pipeline:
    """Return the pipeline that seeds a family's pool parts and registry from one version."""
    return Pipeline(
        [
            node(
                nodes.check_inputs,
                ["repo", "seed_version", "params:family"],
                [
                    "checked_repo",
                    "seed_family",
                    "seed_pin",
                    "seed_manifest",
                    "seed_parts",
                    "seed_labels",
                ],
            ),
            node(
                io_nodes.seed_snapshot,
                [
                    "checked_repo",
                    "s3_client",
                    "params:stage_dir",
                    "params:cache_dir",
                    "seed_family",
                ],
                "seed_snapshot",
            ),
            node(nodes.refuse_older_reseed, ["seed_snapshot", "seed_pin"], "reseed_snapshot"),
            node(nodes.check_labels, ["reseed_snapshot", "seed_labels"], "checked_labels"),
            node(
                io_nodes.ingested_parts,
                ["checked_repo", "s3_client", "params:stage_dir", "seed_family"],
                "ingested_parts",
            ),
            node(nodes.refuse_ingested, ["reseed_snapshot", "ingested_parts"], "seedable_snapshot"),
            node(nodes.refuse_case_variants, ["seedable_snapshot", "seed_parts"], "checked_parts"),
            node(
                nodes.plan_seed,
                {
                    "snapshot": "seedable_snapshot",
                    "manifest": "seed_manifest",
                    "parts": "checked_parts",
                    "labels": "checked_labels",
                    "pin": "seed_pin",
                    "clock": "clock",
                    "run_command": "run_command",
                    "repo": "checked_repo",
                },
                "staged_seed",
            ),
        ]
    )
