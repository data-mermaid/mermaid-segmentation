"""Argparse registration for ``segdata pool ingest coralnet``, free of heavy imports."""

from __future__ import annotations

import argparse
from pathlib import Path

from ...common.stage import DEFAULT_CACHE_DIR


def _parse_source_ids(raw: str) -> list[int]:
    """Parse ``--source-ids 1,2,3`` into a list of ints."""
    return [int(x) for x in raw.split(",")]


_INGEST_SOURCE_IDS_HELP = (
    "Comma-separated source ids to ingest (default: every source in the build run)"
)


def _add_source_ids_flag(p: argparse.ArgumentParser, help_text: str) -> None:
    p.add_argument("--source-ids", type=_parse_source_ids, default=None, help=help_text)


def add_ingest_arguments(p: argparse.ArgumentParser) -> None:
    """Add the ``segdata pool ingest coralnet`` options."""
    p.add_argument(
        "--build-run",
        default="20260623_nogit",
        help="Build run under etl-outputs/coralnet/ to ingest (default: %(default)s)",
    )
    p.add_argument(
        "--stage-dir", type=Path, required=True, help="Local directory the parts are staged in"
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache for the fetched pool parts and registry; the stage dir is read first "
        "(default: %(default)s)",
    )
    _add_source_ids_flag(p, _INGEST_SOURCE_IDS_HELP)
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Concurrent S3 workers (default: MERMAID_CORALNET_ETL_WORKERS, else 16)",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="Verbose logging")
