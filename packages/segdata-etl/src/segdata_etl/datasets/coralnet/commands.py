"""Argparse registration for ``segdata build coralnet``, free of heavy imports."""

from __future__ import annotations

import argparse
import re
from typing import Any

from segdata_etl.datasets.external import add_build_arguments

# The --source-ids value that builds every s<id>/ folder under the scrape prefix.
_ALL_SOURCES = "all"
_SOURCE_ID_SEPARATOR = ";"


def _parse_source_ids(raw: str) -> tuple[int, ...] | None:
    """Parse ``--source-ids``: ``all``, for every source (None), or ids joined by ``;``.

    Raises:
        argparse.ArgumentTypeError: ``raw`` is neither ``all`` nor ids joined by ``;``.
    """
    if raw == _ALL_SOURCES:
        return None
    pieces = raw.split(_SOURCE_ID_SEPARATOR)
    if not all(re.fullmatch(r"\d+", piece) for piece in pieces):
        raise argparse.ArgumentTypeError(
            f"must be all or source ids joined by {_SOURCE_ID_SEPARATOR!r}, such as 3;12, "
            f"not {raw!r}"
        )
    return tuple(int(piece) for piece in pieces)


def _run(args: argparse.Namespace, client: Any) -> int:
    """Run ``build.build``, importing ``build`` on first call."""
    from . import build

    return build.build(args, client)


def add_subcommands(sub: Any) -> None:
    """Register the ``coralnet`` build command on ``sub``."""
    parser = sub.add_parser(
        "coralnet",
        help="Stage a coralnet version of the scrape for publish",
        description="Stage one curated, mapped coralnet version of the scrape for publish.",
    )
    add_build_arguments(parser)
    parser.add_argument(
        "--source-ids",
        type=_parse_source_ids,
        required=True,
        help="'all' for every s<id>/ folder under the scrape prefix, or ids joined by ';'",
    )
    parser.set_defaults(run=_run)
