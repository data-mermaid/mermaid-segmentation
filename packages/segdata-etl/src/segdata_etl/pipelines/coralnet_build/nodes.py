"""Pure nodes of the CoralNet build: the run settings, the checks and the upload plan, and no read or write."""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from segdata_etl.catalog_datasets import CoralNetBuildRun, ScrapeLocation, checked_version_tag
from segdata_etl.common.jpeg_header import STATUSES_WITH_DIMENSIONS
from segdata_etl.datasets.coralnet.annotations import AnnotationsBuild
from segdata_etl.datasets.coralnet.config import DEFAULT_OUTPUT_S3_PREFIX
from segdata_etl.datasets.coralnet.known_exclusions import (
    REJECTED,
    KnownExclusion,
    split_exclusions,
)
from segdata_etl.datasets.coralnet.markers import skipped_mask

logger = logging.getLogger(__name__)

# The separator of a source_ids list: --params splits on commas.
_SOURCE_ID_SEPARATOR = ";"
# The source_ids value that builds every s<id>/ folder under the scrape prefix.
_ALL_SOURCES = "all"


def parse_source_ids(raw: Any, pipeline: str) -> tuple[int, ...] | None:
    """Parse the ``source_ids`` param: ``all``, for every source, or ids joined by ``;``.

    ``pipeline`` names the pipeline that needs the param, in the error for a null ``raw``.

    Raises:
        ValueError: ``raw`` is null, not a string, or neither ``all`` nor ids joined by ``;``.
    """
    if raw is None:
        raise ValueError(
            f"{pipeline} needs `source_ids`: pass source_ids=all for every source, or ids "
            "joined by ';', such as source_ids='3;12'"
        )
    # --params reads 12 as an int, but also 012 as 10, 3:12 as 192 and 0x1F as 31.
    if not isinstance(raw, str):
        raise ValueError(
            f"source_ids must arrive as a string, not {raw!r}; quote the whole option so the "
            "shell keeps the inner quotes, as in \"--params=source_ids='12',version_tag=<run>\""
        )
    if raw == _ALL_SOURCES:
        return None
    pieces = raw.split(_SOURCE_ID_SEPARATOR)
    if not all(re.fullmatch(r"\d+", piece) for piece in pieces):
        raise ValueError(
            f"source_ids must be all or source ids joined by {_SOURCE_ID_SEPARATOR!r}, such as "
            f"3;12, not {raw!r}"
        )
    return tuple(int(piece) for piece in pieces)


def resolve_run(
    version_tag: Any,
    source_ids: Any,
    output_dir: Any,
    overwrite: Any,
    workers: Any,
    default_version: str,
) -> CoralNetBuildRun:
    """Check the run's params and resolve its version and output directory.

    A null ``version_tag`` takes ``default_version``.

    Raises:
        ValueError: A param has the wrong type, ``source_ids`` is null or does not parse, or
            ``workers`` is below 1.
    """
    version = checked_version_tag(version_tag) or default_version
    if not isinstance(output_dir, str):
        raise ValueError(f"output_dir must be a path, not {output_dir!r}")
    # OmegaConf reads a YAML boolean (true, false, yes, off, ...) as a bool; any other value arrives as a string.
    if not isinstance(overwrite, bool):
        raise ValueError(
            f"overwrite must be a YAML boolean such as true or false, not {overwrite!r}"
        )
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError(f"workers must be an integer >= 1, got {workers!r}")
    return CoralNetBuildRun(
        version=version,
        out_dir=Path(output_dir) / version,
        source_ids=parse_source_ids(source_ids, "coralnet_build"),
        overwrite=overwrite,
        workers=workers,
    )


def split_rejected(
    source_ids: list[int], known: Mapping[int, KnownExclusion]
) -> tuple[list[int], list[int]]:
    """Split ``source_ids`` into those to build, in order, and the sorted ``rejected`` ones."""
    rejected = sorted(sid for sid in source_ids if sid in known and known[sid].kind == REJECTED)
    return [sid for sid in source_ids if sid not in rejected], rejected


def _summarize_exclusions(exclusions: dict[str, list[int]], what: str = "excluded") -> list[str]:
    """Return the exclusion summary lines, or an empty list when no source was excluded.

    The first line is the number of excluded sources, e.g. ``3 source(s) excluded`` (``what``
    names the group). One line follows per kind, kinds sorted, listing that kind's source ids
    sorted, e.g. ``labelset_missing: [3, 4]``.
    """
    if not exclusions:
        return []
    n_excluded = sum(len(ids) for ids in exclusions.values())
    lines = [f"{n_excluded} source(s) {what}"]
    lines += [f"{kind}: {sorted(exclusions[kind])}" for kind in sorted(exclusions)]
    return lines


def _log_exclusions(
    exclusions: dict[str, list[int]],
    known: Mapping[int, KnownExclusion],
    included: set[int],
) -> dict[str, list[int]]:
    """Log the build's exclusions against ``known``; return those it does not list.

    Listed exclusions are logged at INFO. Unlisted ones are logged at ERROR, followed by
    ``source_id,kind,reason`` rows to paste into ``known_exclusions.csv`` once the kind is
    filled in. A listed source the build included is logged as a stale entry at WARNING.
    """
    expected, unexpected = split_exclusions(exclusions, known)
    for line in _summarize_exclusions(expected, "excluded as listed in known_exclusions.csv"):
        logger.info("%s", line)
    for line in _summarize_exclusions(unexpected):
        logger.error("%s", line)
    if unexpected:
        logger.error("If permanent, add to known_exclusions.csv (fill in the kind):")
        for kind, ids in sorted(unexpected.items()):
            for sid in ids:
                logger.error("%d,<kind>,%s", sid, kind)
    stale = sorted(included & set(known))
    if stale:
        logger.warning("known_exclusions.csv lists sources the build included: %s", stale)
    return unexpected


def check_annotations(
    build: AnnotationsBuild,
    rejected: list[int],
    known: Mapping[int, KnownExclusion],
    scrape: ScrapeLocation,
    written: list[str],
) -> list[str]:
    """Return the ``written`` files, refused when a source was excluded unlisted or no row was built.

    Logs the exclusion summary first. Sources listed as ``rejected`` were dropped unread and count
    as listed exclusions.

    Raises:
        ValueError: A source not listed in ``known_exclusions.csv`` was excluded, or no source
            produced annotation rows.
    """
    exclusions = {**build.exclusions, REJECTED: rejected} if rejected else build.exclusions
    included = {int(sid) for sid in build.annotations["source_id"].unique()}
    unlisted = _log_exclusions(exclusions, known, included)
    problems = []
    if unlisted:
        summary = _summarize_exclusions(unlisted, "excluded and not listed in known_exclusions.csv")
        problems.append(f"{summary[0]} ({'; '.join(summary[1:])})")
    if build.annotations.empty:
        logger.error("No annotation rows built from s3://%s/%s/", scrape.bucket, scrape.prefix)
        problems.append(f"no annotation rows built from s3://{scrape.bucket}/{scrape.prefix}/")
    if problems:
        raise ValueError("; ".join(problems))
    return written


def accounting_sources(images: pd.DataFrame) -> tuple[list[int], list[int]]:
    """Return the sources whose markers to read, and those with a ``not_found`` image to look up in the pool."""
    marker_sources = sorted(int(sid) for sid in images["source_id"].unique())
    not_found = images["header_status"].astype(str) == "not_found"
    missing_sources = sorted(int(sid) for sid in images.loc[not_found, "source_id"].unique())
    return marker_sources, missing_sources


def _pooled_mask(images_df: pd.DataFrame, pooled: Mapping[int, frozenset[int]]) -> pd.Series:
    """Whether each row's ``image_id`` is among the pooled ids of its ``source_id``."""
    return pd.Series(
        [
            int(iid) in pooled.get(int(sid), frozenset())
            for sid, iid in zip(images_df["source_id"], images_df["image_id"], strict=True)
        ],
        index=images_df.index,
        dtype=bool,
    )


def _log_header_statuses(
    images_df: pd.DataFrame,
    pooled: Mapping[int, frozenset[int]],
    skipped: Mapping[int, frozenset[str]],
) -> pd.Series:
    """Log the image count per ``header_status``; return which images are unaccounted for.

    An image is accounted for when it has dimensions, is ``not_found`` in the scrape bucket but
    present in the dataset pool (``pooled`` maps a source id to its pooled image ids), or is
    ``not_found`` and listed as skipped in its source's marker (CoralNet could not serve it).
    The last two are logged as their own counts.
    """
    counts = images_df["header_status"].astype(str).value_counts().sort_index()
    for status, count in counts.items():
        logger.info("header_status %s: %d", status, count)
    status = images_df["header_status"].astype(str)
    no_dimensions = ~status.isin(STATUSES_WITH_DIMENSIONS)
    not_found = status == "not_found"
    in_pool = not_found & _pooled_mask(images_df, pooled)
    skip = not_found & skipped_mask(images_df, skipped)
    if in_pool.any():
        logger.info("not_found in the scrape bucket but pooled: %d", int(in_pool.sum()))
    if (skip & ~in_pool).any():
        logger.info("not_found and skipped by the scraper: %d", int((skip & ~in_pool).sum()))
    return no_dimensions & ~in_pool & ~skip


def check_images(
    images: pd.DataFrame,
    skipped: Mapping[int, frozenset[str]],
    pooled: Mapping[int, frozenset[int]],
    written: list[str],
) -> list[str]:
    """Return the ``written`` files, refused when an image is unaccounted for.

    An image without dimensions, such as a ``not_found`` or ``corrupt`` one, is accounted for
    only when it is ``not_found`` and is in the dataset pool or listed as skipped in its source's
    marker.

    Raises:
        ValueError: An image is unaccounted for; the message names the count per status and the
            sources.
    """
    unaccounted = images[_log_header_statuses(images, pooled, skipped)]
    if not unaccounted.empty:
        statuses = unaccounted["header_status"].astype(str).value_counts().sort_index()
        sources = sorted(int(sid) for sid in unaccounted["source_id"].unique())
        raise ValueError(
            f"{len(unaccounted)} image(s) have no dimensions and are neither pooled nor skipped "
            f"({', '.join(f'{s}: {n}' for s, n in statuses.items())}) in source(s) {sources}"
        )
    return written


def upload_plan(run: CoralNetBuildRun, files: list[str]) -> dict[str, str]:
    """Map each local file to its key under ``etl-outputs/coralnet/<version>/``, in order."""
    return {path: f"{DEFAULT_OUTPUT_S3_PREFIX}/{run.version}/{Path(path).name}" for path in files}


def refuse_existing(
    existing: list[str], run: CoralNetBuildRun, scrape: ScrapeLocation, plan: dict[str, str]
) -> dict[str, str]:
    """Return ``plan``, refused when a key exists and the run does not overwrite.

    Raises:
        RuntimeError: A target key exists and ``overwrite`` is false; names the first such key.
    """
    if existing and not run.overwrite:
        raise RuntimeError(
            f"s3://{scrape.bucket}/{existing[0]} already exists; "
            "pass --params overwrite=true to replace it"
        )
    return plan


def annotations_parquet(run: CoralNetBuildRun, uploaded: dict[str, str]) -> str:
    """Return the path of the run's annotations parquet, for the images stage.

    ``uploaded`` is only a dependency: the images stage starts once the annotations are uploaded.
    """
    return str(run.path("annotations"))
