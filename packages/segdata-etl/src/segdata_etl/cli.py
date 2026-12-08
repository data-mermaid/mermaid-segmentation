"""``segdata`` console script: ``build``, ``ingest``, ``taxonomy``, ``promote``, ``features``, ``pool`` and ``version``.

``build coralnet`` builds the CoralNet annotations and images parquets that ``pool ingest coralnet`` reads.
``taxonomy`` stages the MERMAID benthic taxonomy.
``promote`` publishes what ``version build`` and ``taxonomy`` staged, and with
``--pool`` a family's staged pool parts. ``pool seed`` splits a dataset version into per-group
pool parts and a label registry, ``pool ingest coralnet`` stages a part for each changed CoralNet
source, ``pool ingest mermaid`` stages the part of MERMAID's confirmed annotations,
``pool ingest <name>`` stages a part per group of the ``catlin_seaview``,
``moorea_labeled_corals``, ``pacific_labeled_corals`` or ``benthos_yuval`` prefix that ``ingest``
published, ``pool ingest coralscapes_v2`` and ``pool ingest ucsd_mosaics`` stage a dense part per
group of a pinned Hugging Face revision, ``pool snapshot-mappings coralnet``
writes a snapshot of the live CoralNet label mappings, and ``version build`` stages a version
resolved from pool parts by a committed selection.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import click

from . import features, taxonomy
from . import promote as promote_module
from .common.release import INGEST_BUCKET, ingest_prefix
from .common.s3_objects import make_s3_client
from .datasets import benthos_yuval as benthos_yuval_build
from .datasets import catlin_seaview as catlin_seaview_build
from .datasets import coralscapes_v2, mermaid, ucsd_mosaics
from .datasets import moorea_labeled_corals as moorea_labeled_corals_build
from .datasets import pacific_labeled_corals as pacific_labeled_corals_build
from .datasets.coralnet import commands as coralnet_commands
from .ingest import (
    benthos_yuval,
    catlin_seaview,
    moorea_labeled_corals,
    pacific_labeled_corals,
)
from .label_maps import coralnet_api
from .pool import build as pool_build
from .pool import seed as pool_seed

DEFAULT_WORKERS = 16

# Kedro loads ``<package>.cli.cli`` as the project's extra ``kedro`` commands; segdata adds none.
cli = click.Group()
WORKDIR_ROOT = Path("outputs") / "external-datasets"

# Each ingest module exports ``add_arguments(parser, *, workdir)`` and ``run(args, client) -> int``; its
# module name is the ``segdata ingest`` subcommand. A new ingest dataset needs an entry here and, when
# it is pooled, one in _EXTERNAL_POOL_INGESTS.
DATASET_MODULES: tuple[ModuleType, ...] = (
    catlin_seaview,
    moorea_labeled_corals,
    pacific_labeled_corals,
    benthos_yuval,
)


def default_workdir(dataset: str) -> Path:
    """Return the default local working directory for ``dataset``."""
    return WORKDIR_ROOT / dataset


def _client_for(args: argparse.Namespace) -> Any:
    """Build the S3 client, pooled for ``--workers`` threads when the subcommand has the flag."""
    return make_s3_client(workers=getattr(args, "workers", None))


def _shared_parser(dataset: str) -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("--bucket", default=INGEST_BUCKET)
    parent.add_argument("--prefix", default=ingest_prefix(dataset))
    parent.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parent.add_argument("--dry-run", action="store_true")
    parent.add_argument(
        "--no-skip-existing-s3", dest="skip_existing_s3", action="store_false", default=True
    )
    parent.add_argument("--overwrite", action="store_true")
    parent.add_argument("-v", "--verbose", action="store_true")
    return parent


def _pool_ingest_parser() -> argparse.ArgumentParser:
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--stage-dir", type=Path, required=True, help="Local directory the pool parts are staged in"
    )
    parent.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parent.add_argument("-v", "--verbose", action="store_true")
    return parent


# Each external pool ingest module exports ``add_arguments``, ``run(args, client)`` and ``DATASET``.
_EXTERNAL_POOL_INGESTS: tuple[tuple[ModuleType, str], ...] = (
    (catlin_seaview_build, "Stage a part per region of the ingested Catlin Seaview prefix"),
    (moorea_labeled_corals_build, "Stage a part per year of the ingested Moorea prefix"),
    (pacific_labeled_corals_build, "Stage a part per site of the ingested Pacific prefix"),
    (benthos_yuval_build, "Stage a dense part per site of the ingested Benthos tiles and masks"),
    (coralscapes_v2, "Stage a dense part per split of a Coralscapes V2 Hugging Face revision"),
    (ucsd_mosaics, "Stage a dense part per site of a UCSD mosaics Hugging Face revision"),
)


def _add_external_pool_ingests(ingest_sub: Any) -> None:
    for module, help_text in _EXTERNAL_POOL_INGESTS:
        parser = ingest_sub.add_parser(
            module.DATASET, help=f"{help_text}, and the labels", parents=[_pool_ingest_parser()]
        )
        module.add_arguments(parser)
        parser.set_defaults(run=module.run)


def _add_taxonomy_subcommand(top: Any) -> None:
    parser = top.add_parser("taxonomy", help="Fetch and stage the MERMAID benthic taxonomy")
    taxonomy.add_arguments(parser)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.set_defaults(
        func=lambda args: taxonomy.run_taxonomy(args, source_client=_client_for(args))
    )


def _add_promote_subcommand(top: Any) -> None:
    promote = top.add_parser(
        "promote",
        help="Upload a staged dataset or taxonomy version, or a pool family's staged parts, "
        "write-once",
    )
    promote.add_argument("--stage-dir", type=Path, required=True, help="Local stage directory")
    target = promote.add_mutually_exclusive_group(required=True)
    target.add_argument("--dataset", help="Dataset name to promote")
    target.add_argument("--taxonomy", help="Taxonomy name to promote")
    target.add_argument("--pool", help="Pool family whose staged parts and registries to promote")
    promote.add_argument(
        "--version", help="Version to promote; required with --dataset or --taxonomy"
    )
    promote.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    promote.add_argument("-v", "--verbose", action="store_true")
    promote.set_defaults(run=_run_promote)


def _add_features_subcommand(top: Any) -> None:
    parser = top.add_parser("features", help="Attach feature sets to published dataset versions")
    features_sub = parser.add_subparsers(dest="command", required=True)
    attach = features_sub.add_parser(
        "attach", help="Copy existing feature vectors into a published version as a feature set"
    )
    features.add_arguments(attach)
    attach.set_defaults(run=features.run)


def _add_pool_subcommands(top: Any) -> None:
    pool = top.add_parser("pool", help="Seed, ingest and snapshot the dataset pool")
    pool_sub = pool.add_subparsers(dest="command", required=True)
    seed = pool_sub.add_parser(
        "seed", help="Split a dataset version into per-group pool parts and a label registry"
    )
    pool_seed.add_arguments(seed)
    seed.set_defaults(run=pool_seed.run)
    ingest = pool_sub.add_parser("ingest", help="Stage pool parts from a source")
    ingest_sub = ingest.add_subparsers(dest="ingest_source", required=True)
    coralnet = ingest_sub.add_parser(
        "coralnet",
        help="Stage a part for each CoralNet source of a build run that changed, and the labels",
    )
    coralnet_commands.add_ingest_arguments(coralnet)
    coralnet.set_defaults(run=_run_coralnet_ingest)
    mermaid_ingest = ingest_sub.add_parser(
        "mermaid", help="Stage the part of MERMAID's confirmed annotations, and the labels"
    )
    mermaid.add_arguments(mermaid_ingest)
    mermaid_ingest.set_defaults(run=mermaid.run)
    _add_external_pool_ingests(ingest_sub)
    snapshot = pool_sub.add_parser(
        "snapshot-mappings", help="Write a snapshot of a provider's live MERMAID label mappings"
    )
    snapshot_sub = snapshot.add_subparsers(dest="mapping_provider", required=True)
    snapshot_coralnet = snapshot_sub.add_parser(
        "coralnet", help="Fetch the CoralNet label mappings and write their snapshot JSON"
    )
    snapshot_coralnet.add_argument(
        "--out", type=Path, required=True, help="Path the snapshot JSON is written to"
    )
    snapshot_coralnet.add_argument("-v", "--verbose", action="store_true")
    snapshot_coralnet.set_defaults(func=_run_snapshot_coralnet_mappings)


def _run_snapshot_coralnet_mappings(args: argparse.Namespace) -> int:
    """Fetch the live CoralNet label mappings and write them to ``args.out``."""
    mappings = coralnet_api.fetch_coralnet_label_mappings()
    args.out.write_text(json.dumps(mappings.to_json(), indent=2) + "\n", encoding="utf-8")
    return 0


def _run_coralnet_ingest(args: argparse.Namespace, client: Any) -> int:
    """Run ``ingest.run_ingest``, importing the CoralNet ingest on first call."""
    from .datasets.coralnet import ingest

    return ingest.run_ingest(args, client=client)


def _add_version_subcommands(top: Any) -> None:
    version = top.add_parser("version", help="Stage a dataset version resolved from the pool")
    version_sub = version.add_subparsers(dest="command", required=True)
    build = version_sub.add_parser(
        "build", help="Stage the version a committed selection resolves from pool parts"
    )
    pool_build.add_arguments(build)
    build.set_defaults(run=pool_build.run)


def _promote_usage_error(args: argparse.Namespace) -> str | None:
    """A usage error when ``--version`` is given with ``--pool`` or missing without it, else None."""
    if args.pool is not None and args.version is not None:
        return "--version does not apply to --pool"
    if args.pool is None and args.version is None:
        return "--version is required with --dataset or --taxonomy"
    return None


def _run_promote(args: argparse.Namespace, client: Any) -> int:
    if args.pool is not None:
        promote_module.promote_pool(
            client, stage_dir=args.stage_dir, family=args.pool, workers=args.workers
        )
        return 0
    if args.taxonomy is not None:
        promote_module.promote_taxonomy(
            client,
            stage_dir=args.stage_dir,
            name=args.taxonomy,
            version=args.version,
            workers=args.workers,
        )
        return 0
    promote_module.promote(
        client,
        stage_dir=args.stage_dir,
        dataset=args.dataset,
        version=args.version,
        workers=args.workers,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser: ``build``, one ``ingest`` entry per dataset, ``taxonomy``, ``promote``, ``features``, ``pool`` and ``version``.

    ``build`` holds the CoralNet stages; every other dataset is staged with ``pool ingest <name>``.
    """
    parser = argparse.ArgumentParser(prog="segdata", description=__doc__)
    top = parser.add_subparsers(dest="action", required=True)
    build = top.add_parser(
        "build",
        help="Build dataset tables for the pool ingests; the raw loaders are 'segdata ingest'",
    )
    build_sub = build.add_subparsers(dest="dataset", required=True)
    coralnet_commands.add_subcommands(build_sub)
    ingest = top.add_parser("ingest", help="Validate and load an external dataset's raw release")
    ingest_sub = ingest.add_subparsers(dest="dataset", required=True)
    for module in DATASET_MODULES:
        name = module.__name__.rsplit(".", 1)[-1]
        dataset_parser = ingest_sub.add_parser(name, parents=[_shared_parser(name)])
        module.add_arguments(dataset_parser, workdir=default_workdir(name))
        dataset_parser.set_defaults(run=module.run)
    _add_taxonomy_subcommand(top)
    _add_promote_subcommand(top)
    _add_features_subcommand(top)
    _add_pool_subcommands(top)
    _add_version_subcommands(top)
    return parser


def _configure_logging(verbose: bool) -> None:
    """Log to stderr so stdout carries only the machine-readable report lines."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` and run the chosen CoralNet stage or external dataset pipeline.

    Returns:
        The exit code of the chosen pipeline.
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.action == "promote" and (error := _promote_usage_error(args)):
        parser.error(error)
    _configure_logging(args.verbose)
    if hasattr(args, "func"):
        return int(args.func(args))
    return int(args.run(args, _client_for(args)))


if __name__ == "__main__":
    raise SystemExit(main())
