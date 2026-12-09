"""``segdata`` console script: ``taxonomy`` and ``promote``.

``taxonomy`` stages the MERMAID benthic taxonomy.
``promote`` publishes what ``kedro run --pipelines=version_build`` and ``taxonomy`` staged, and with
``--pool`` a family's staged pool parts.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import click

from . import promote as promote_module
from . import taxonomy
from .common.s3_objects import make_s3_client

DEFAULT_WORKERS = 16

# Kedro loads ``<package>.cli.cli`` as the project's extra ``kedro`` commands; segdata adds none.
cli = click.Group()


def _client_for(args: argparse.Namespace) -> Any:
    """Build the S3 client, pooled for ``--workers`` threads when the subcommand has the flag."""
    return make_s3_client(workers=getattr(args, "workers", None))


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
    """Build the top-level parser: ``taxonomy`` and ``promote``.

    Every raw release is published with ``kedro run --pipelines=<name>_raw_ingest``, and every pool
    family is staged with ``kedro run --pipelines=<name>_pool_ingest``.
    """
    parser = argparse.ArgumentParser(prog="segdata", description=__doc__)
    top = parser.add_subparsers(dest="action", required=True)
    _add_taxonomy_subcommand(top)
    _add_promote_subcommand(top)
    return parser


def _configure_logging(verbose: bool) -> None:
    """Log to stderr so stdout carries only the machine-readable report lines."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` and run the chosen subcommand.

    Returns:
        The exit code of the chosen subcommand.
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
