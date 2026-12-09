"""Argparse registration for ``segdata build coralnet``, free of heavy imports."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

_DEFAULT_OUTPUT_DIR = Path("outputs/coralnet-dataset")


def _stage(name: str) -> Callable[[argparse.Namespace], int]:
    """Return a handler that runs ``build._cmd_<name>``, importing ``build`` on first call."""

    def run(args: argparse.Namespace) -> int:
        from . import build

        return int(getattr(build, f"_cmd_{name}")(args))

    return run


def _parse_source_ids(raw: str) -> list[int]:
    """Parse ``--source-ids 1,2,3`` into a list of ints."""
    return [int(x) for x in raw.split(",")]


def _add_common_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--version-tag", default=None, help="Override version tag (default: YYYYMMDD_<sha>)"
    )
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace files that already exist under etl-outputs/coralnet/<version>/",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=_DEFAULT_OUTPUT_DIR,
        help="Local output directory; files go under <output-dir>/<version>/",
    )
    p.add_argument(
        "--upload-to-s3",
        action="store_true",
        help="Upload outputs to etl-outputs/coralnet/<version>/ after writing them locally",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Concurrent S3 workers (default: MERMAID_CORALNET_ETL_WORKERS, else 16)",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")


def _add_source_ids_flag(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--source-ids",
        type=_parse_source_ids,
        default=None,
        help="Comma-separated source ids (default: every s<id>/ folder under the prefix)",
    )


def add_subcommands(sub: Any) -> None:
    """Register the ``coralnet`` command and its stage subcommands on ``sub``."""
    coralnet = sub.add_parser(
        "coralnet",
        help="Build the CoralNet annotations and images parquets",
        description="Build the CoralNet annotations and images parquets.",
    )
    stages = coralnet.add_subparsers(dest="command", required=True)

    p_anns = stages.add_parser("build-annotations", help="Merge per-source CSVs into one parquet")
    _add_common_flags(p_anns)
    _add_source_ids_flag(p_anns)
    p_anns.set_defaults(func=_stage("build_annotations"))

    p_imgs = stages.add_parser("build-images", help="Scan JPEG headers into an images parquet")
    _add_common_flags(p_imgs)
    p_imgs.add_argument("--annotations", type=Path, required=True, help="Annotations parquet")
    p_imgs.set_defaults(func=_stage("build_images"))

    p_all = stages.add_parser("all", help="Run every stage in order with one version tag")
    _add_common_flags(p_all)
    _add_source_ids_flag(p_all)
    p_all.set_defaults(func=_stage("all"))
