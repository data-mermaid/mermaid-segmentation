"""``segdata`` console script: ``build``, ``ingest``, ``taxonomy``, ``split``, ``publish`` and ``features``.

``build coralnet`` builds the CoralNet annotations and images parquets; ``build <dataset>`` stages a
version of an external dataset from its ingest prefix, a Hugging Face revision or the MERMAID annotations.
``taxonomy`` stages the MERMAID benthic taxonomy.
``publish`` publishes a staged dataset or taxonomy version.
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import fields
from pathlib import Path
from types import ModuleType
from typing import Any

from segdata_spec import DATASET_BUCKET

from . import features, taxonomy
from . import publish as publish_module
from .common.cli_flags import pin_flags
from .common.release import INGEST_BUCKET, ingest_prefix
from .common.s3_objects import make_s3_client
from .datasets import benthos_yuval as benthos_yuval_build
from .datasets import catlin_seaview as catlin_seaview_build
from .datasets import coralscapes_v2 as coralscapes_v2_build
from .datasets import mermaid as mermaid_build
from .datasets import moorea_labeled_corals as moorea_labeled_corals_build
from .datasets import pacific_labeled_corals as pacific_labeled_corals_build
from .datasets import ucsd_mosaics as ucsd_mosaics_build
from .datasets.coralnet import commands as coralnet_commands
from .ingest import (
    benthos_yuval,
    catlin_seaview,
    moorea_labeled_corals,
    pacific_labeled_corals,
)
from .splits import builder as split_builder
from .splits import leakage as split_leakage
from .splits.builder import SplitParams

DEFAULT_WORKERS = 16
WORKDIR_ROOT = Path("outputs") / "external-datasets"

# Each ingest module exports ``add_arguments(parser, *, workdir)`` and ``run(args, client) -> int``; its
# module name is the ``segdata ingest`` subcommand.
DATASET_MODULES: tuple[ModuleType, ...] = (
    catlin_seaview,
    moorea_labeled_corals,
    pacific_labeled_corals,
    benthos_yuval,
)

# Each build module exports ``add_build_arguments(parser)`` and ``build(args, client) -> int``; its
# module name is the ``segdata build`` subcommand.
BUILD_MODULES: tuple[ModuleType, ...] = (
    catlin_seaview_build,
    moorea_labeled_corals_build,
    pacific_labeled_corals_build,
    benthos_yuval_build,
    coralscapes_v2_build,
    ucsd_mosaics_build,
    mermaid_build,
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


def _split_cache_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cache-dir", type=Path, required=True, help="Local segdata cache")
    parser.add_argument("--bucket", default=DATASET_BUCKET, help="Bucket holding the versions")
    parser.add_argument("-v", "--verbose", action="store_true")


def _split_build_flags(parser: argparse.ArgumentParser) -> None:
    pin_flags(parser, "", "the curated coralnet dataset")
    pin_flags(parser, "taxonomy-", "the mermaid-benthic taxonomy")
    _split_cache_flags(parser)
    inputs = {
        "--near-dup-labels": "Near-duplicate pair labels CSV; dup / unsure pairs link sources",
        "--metadata": "Source metadata CSV: source_id, admins, latitude, longitude",
        "--test-sources": "Source ids whose groups go to test, one per line",
        "--exclude-sources": "Source ids left out entirely, one per line",
        "--training-config": "Training config; its training.class_subset is the class space",
    }
    for flag, help_text in inputs.items():
        parser.add_argument(flag, type=Path, required=True, help=help_text)
    parser.add_argument("--out-dir", type=Path, required=True)
    defaults = SplitParams()
    tuning_help = {
        "val_frac": "Share of images assigned to val",
        "test_frac": "Share of images assigned to test",
        "max_group_frac": "Largest group, as a share of the smaller eval split's image target, that may go to val or test",
        "max_id_gap": "Max source ID gap for two sources to count as one project",
        "max_km": "Max distance in km for two sources to count as one project",
        "min_class_points": "Min points a class needs to be counted in the class space",
        "min_eval_points": "Min points per class that val and test should hold",
        "w_coverage": "Annealing weight on class coverage of val and test",
        "w_size": "Annealing weight on split size deviation",
        "iters": "Annealing iterations per restart",
        "restarts": "Annealing restarts; the best run wins",
        "seed": "Random seed for annealing",
    }
    for field in fields(SplitParams):
        parser.add_argument(
            "--" + field.name.replace("_", "-"),
            type=type(getattr(defaults, field.name)),
            default=getattr(defaults, field.name),
            help=tuning_help[field.name] + " (default: %(default)s)",
        )


def _add_split_subcommands(top: Any) -> None:
    split = top.add_parser("split", help="Build or check the CoralNet train/val/test split")
    split_sub = split.add_subparsers(dest="command", required=True)
    build = split_sub.add_parser("build", help="Build a CoralNet split into --out-dir")
    _split_build_flags(build)
    build.set_defaults(run=split_builder.run)
    leakage = split_sub.add_parser("leakage", help="Check a split file for cross-split images")
    leakage.add_argument("--split-file", type=Path, required=True)
    pin_flags(leakage, "", "the coralnet dataset")
    _split_cache_flags(leakage)
    leakage.add_argument("--out-dir", type=Path, default=None, help="Write the report CSVs here")
    leakage.set_defaults(run=split_leakage.run)


def _add_taxonomy_subcommand(top: Any) -> None:
    parser = top.add_parser("taxonomy", help="Fetch and stage the MERMAID benthic taxonomy")
    taxonomy.add_arguments(parser)
    parser.add_argument("-v", "--verbose", action="store_true")
    parser.set_defaults(
        func=lambda args: taxonomy.run_taxonomy(args, source_client=_client_for(args))
    )


def _add_publish_subcommand(top: Any) -> None:
    publish = top.add_parser(
        "publish",
        help="Upload a staged dataset or taxonomy version write-once",
    )
    publish.add_argument("--stage-dir", type=Path, required=True, help="Local stage directory")
    target = publish.add_mutually_exclusive_group(required=True)
    target.add_argument("--dataset", help="Dataset name to publish")
    target.add_argument("--taxonomy", help="Taxonomy name to publish")
    publish.add_argument(
        "--version", help="Version to publish; required with --dataset or --taxonomy"
    )
    publish.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    publish.add_argument("-v", "--verbose", action="store_true")
    publish.set_defaults(run=_run_publish)


def _add_features_subcommand(top: Any) -> None:
    parser = top.add_parser("features", help="Attach feature sets to published dataset versions")
    features_sub = parser.add_subparsers(dest="command", required=True)
    attach = features_sub.add_parser(
        "attach", help="Copy existing feature vectors into a published version as a feature set"
    )
    features.add_arguments(attach)
    attach.set_defaults(run=features.run)


def _publish_usage_error(args: argparse.Namespace) -> str | None:
    """A usage error when ``--version`` is missing, else None."""
    if args.version is None:
        return "--version is required with --dataset or --taxonomy"
    return None


def _run_publish(args: argparse.Namespace, client: Any) -> int:
    if args.taxonomy is not None:
        publish_module.publish_taxonomy(
            client,
            stage_dir=args.stage_dir,
            name=args.taxonomy,
            version=args.version,
            workers=args.workers,
        )
        return 0
    publish_module.publish(
        client,
        stage_dir=args.stage_dir,
        dataset=args.dataset,
        version=args.version,
        workers=args.workers,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level parser: ``build``, one ``ingest`` entry per dataset, ``taxonomy``, ``split``, ``publish`` and ``features``.

    ``build`` holds the CoralNet stages and one entry per external dataset.
    """
    parser = argparse.ArgumentParser(prog="segdata", description=__doc__)
    top = parser.add_subparsers(dest="action", required=True)
    build = top.add_parser(
        "build",
        help="Build dataset tables; the raw loaders are 'segdata ingest'",
    )
    build_sub = build.add_subparsers(dest="dataset", required=True)
    coralnet_commands.add_subcommands(build_sub)
    for module in BUILD_MODULES:
        name = module.__name__.rsplit(".", 1)[-1]
        dataset_parser = build_sub.add_parser(name, help=f"Stage a {name} version for publish")
        module.add_build_arguments(dataset_parser)
        dataset_parser.set_defaults(run=module.build)
    ingest = top.add_parser("ingest", help="Validate and load an external dataset's raw release")
    ingest_sub = ingest.add_subparsers(dest="dataset", required=True)
    for module in DATASET_MODULES:
        name = module.__name__.rsplit(".", 1)[-1]
        dataset_parser = ingest_sub.add_parser(name, parents=[_shared_parser(name)])
        module.add_arguments(dataset_parser, workdir=default_workdir(name))
        dataset_parser.set_defaults(run=module.run)
    _add_split_subcommands(top)
    _add_taxonomy_subcommand(top)
    _add_publish_subcommand(top)
    _add_features_subcommand(top)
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
    if args.action == "publish" and (error := _publish_usage_error(args)):
        parser.error(error)
    _configure_logging(args.verbose)
    if hasattr(args, "func"):
        return int(args.func(args))
    return int(args.run(args, _client_for(args)))


if __name__ == "__main__":
    raise SystemExit(main())
