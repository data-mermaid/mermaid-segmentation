"""``segdata build coralnet``: stage one curated, mapped ``coralnet`` version from the scrape.

The scrape's CSVs give the annotations, one probe per annotated image gives its object facts and
size, the committed curation inputs apply, and the MERMAID LabelMapping API maps the labels onto
the pinned taxonomy. The version is staged under ``--stage-dir`` for ``segdata publish``, with a
``copies.jsonl`` from the scrape bucket for each image the image store lacks.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa

from coralnet_scraper.config import get_bucket, get_prefix
from segdata_etl.common import versions
from segdata_etl.common.copy_plan import copy_plan
from segdata_etl.common.labels import load_taxonomy, taxonomy_pin_from_args
from segdata_etl.common.release import list_keys
from segdata_etl.common.s3_objects import EXTENSIONS
from segdata_etl.common.stage import stage_version
from segdata_etl.common.store_keys import assign_store_keys, stored_matches
from segdata_etl.datasets.external import build_command
from segdata_etl.label_maps.coralnet_api import (
    CoralNetLabelMappings,
    api_labels,
    fetch_coralnet_label_mappings,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import probe_repo
from segdata_spec.manifest import LabelMapping, SourceInfo
from segdata_spec.read import Taxonomy
from segdata_spec.schema import IMAGES_SCHEMA, DatasetTables

from .annotations import AnnotationsBuild, build_annotations, list_source_folders
from .curate.build import CuratedTables, curate_frames
from .ingest import (
    FAMILY,
    IMAGE_PREFIX,
    SOURCE_TYPE,
    _revisions,
    _source_key,
    labels_table,
    refuse_suffixed_keys,
    scrape_tables,
    stored_by_stem,
)
from .known_exclusions import (
    LEFT_OUT_KINDS,
    KnownExclusion,
    load_known_exclusions,
    split_exclusions,
)
from .markers import read_markers, skipped_of

logger = logging.getLogger("segdata_etl.datasets.coralnet")

_CURATE_DATA = Path(__file__).resolve().parent / "curate" / "data"
OVERRIDES_PATH = _CURATE_DATA / "annotation_overrides.parquet"
BLACKLIST_PATH = _CURATE_DATA / "image_blacklist.parquet"
# Under ``--stage-dir``: where the pinned taxonomy is synced.
_TAXONOMY_CACHE = "cache"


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
    known: dict[int, KnownExclusion],
    included: set[int],
) -> bool:
    """Log the build's exclusions against ``known``; return whether any is not listed there.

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
    return bool(unexpected)


def _left_out(
    source_ids: Sequence[int], known: Mapping[int, KnownExclusion]
) -> dict[str, list[int]]:
    """Map each left-out kind to the ids among ``source_ids`` that ``known`` lists under it."""
    left_out: dict[str, list[int]] = {}
    for sid in sorted(source_ids):
        if sid in known and known[sid].kind in LEFT_OUT_KINDS:
            left_out.setdefault(known[sid].kind, []).append(sid)
    return left_out


def _read_annotations(
    bucket: str, prefix: str, source_ids: Sequence[int], *, workers: int
) -> AnnotationsBuild:
    """Merge the CSVs of ``source_ids``; sources of a left-out kind are dropped unread.

    Raises:
        RuntimeError: A source not listed in ``known_exclusions.csv`` was excluded, or no
            source produced annotation rows.
        ValueError: Two included sources give one Label ID different names.
    """
    known = load_known_exclusions()
    left_out = _left_out(source_ids, known)
    skip = {sid for ids in left_out.values() for sid in ids}
    build = build_annotations(
        [sid for sid in source_ids if sid not in skip],
        bucket=bucket,
        prefix=prefix,
        workers=workers,
    )
    included = {int(sid) for sid in build.annotations["source_id"].unique()}
    if _log_exclusions({**build.exclusions, **left_out}, known, included):
        raise RuntimeError("sources not listed in known_exclusions.csv were excluded; see the log")
    if build.annotations.empty:
        raise RuntimeError(f"no annotation rows built from s3://{bucket}/{prefix}/")
    return build


def _mapped_labels(
    id2name: dict[str, Any], mappings: CoralNetLabelMappings, taxonomy: Taxonomy
) -> tuple[pa.Table, LabelMapping]:
    """Map the build's labels by ``mappings`` onto the taxonomy's benthic attributes.

    Raises:
        ValueError: A mapped benthic attribute or growth form is absent from the taxonomy.
    """
    names = labels_table(id2name).select(["label_id", "name"]).to_pylist()
    return api_labels(
        {row["label_id"]: row["name"] or None for row in names},
        mappings,
        set(taxonomy.benthic_attributes.column("id").to_pylist()),
        set(taxonomy.growth_forms.column("id").to_pylist()),
    )


def _suffixed_key(row: Mapping[str, Any], suffix: str) -> str:
    return f"{row['group']}/{row['image_id']}~{suffix}.{EXTENSIONS[row['media_type']]}"


def _store_keyed(
    client: Any,
    images: pa.Table,
    stored: frozenset[str],
    from_store: frozenset[str],
    *,
    workers: int,
) -> tuple[pa.Table, frozenset[str]]:
    """Key each image so no published object is replaced; return the rows and the stored ids.

    ``stored`` holds the image store's key stems. An image of ``from_store`` was probed in the
    store and keeps its stored key. The stored ids are those images, and the images whose
    unsuffixed key the store holds with the same bytes.
    """
    rows = [row for row in images.to_pylist() if row["image_id"] not in from_store]
    matches = stored_matches(client, rows, stored, IMAGE_PREFIX, workers=workers)
    keys = assign_store_keys(rows, stored, matches, _suffixed_key)
    keyed = [{**row, "key": key} for row, key in zip(rows, keys, strict=True)]
    kept = [row for row in images.to_pylist() if row["image_id"] in from_store]
    table = pa.Table.from_pylist(keyed + kept, schema=IMAGES_SCHEMA).sort_by("image_id")
    return table, matches | from_store


def _override_ids(overrides: pd.DataFrame) -> frozenset[str]:
    return frozenset(overrides["image_id"].astype(str))


def _refuse_unnamed_override_labels(
    overrides: pd.DataFrame, annotations: pd.DataFrame, id2name: Mapping[str, str]
) -> None:
    """Refuse override labels that no included labelset names, on images the build includes.

    Raises:
        ValueError: An override of an included image carries such a label; names the labels
            and the images.
    """
    applied = overrides[overrides["image_id"].astype(str).isin(set(annotations["image_id"]))]
    unnamed = applied[~applied["coralnet_id"].astype(str).isin(set(id2name))]
    if len(unnamed):
        raise ValueError(
            f"overrides carry label_ids {sorted(set(unnamed['coralnet_id'].tolist()))} that no"
            f" included labelset names, on images {sorted(set(unnamed['image_id'].astype(str)))};"
            " update or remove those overrides"
        )


def _curated(
    images: pa.Table, points: pa.Table, overrides: pd.DataFrame, blacklist_ids: set[str]
) -> CuratedTables:
    """Apply ``overrides`` and drop the ``blacklist_ids`` images with their points.

    Raises:
        ValueError: An overridden image has a suffixed key.
    """
    frame = images.to_pandas()
    overridden = frame[frame["image_id"].isin(_override_ids(overrides))]
    refuse_suffixed_keys(overridden["key"])
    return curate_frames(frame, points.to_pandas(), overrides, blacklist_ids)


def _source_ids(
    client: Any, bucket: str, prefix: str, requested: tuple[int, ...] | None
) -> list[int]:
    """Return the requested source ids, else every ``s<id>/`` folder under the scrape prefix."""
    if requested is not None:
        return list(requested)
    return list_source_folders(client, bucket, prefix)


def _command(args: argparse.Namespace) -> str:
    """Reconstruct ``segdata build coralnet`` from the options that shape the version."""
    ids = "all" if args.source_ids is None else ";".join(str(sid) for sid in args.source_ids)
    return build_command(FAMILY, args, ["--source-ids", ids])


def _label_mappings_bytes(mappings: CoralNetLabelMappings) -> bytes:
    return (json.dumps(mappings.to_json(), sort_keys=True, indent=2) + "\n").encode()


def build(args: argparse.Namespace, client: Any) -> int:
    """Stage one ``coralnet`` version of the scrape under ``args.stage_dir``.

    Returns:
        0 once the version is staged.

    Raises:
        FileNotFoundError: No repo root holding ``uv.lock`` is found.
        PublishRefused: The pinned taxonomy is not published; nothing of the scrape is read.
        ValueError: ``MERMAID_CORALNET_BUCKET`` is unset, a mapped label is absent from the
            pinned taxonomy, an override carries a label no included labelset names, or an
            overridden image has a suffixed key; nothing is staged.
        RuntimeError: An unlisted source was excluded, no annotation row was built, or a source's
            completion marker has no ``completed_at``.
        SourceChanged: An original was replaced between its HEAD and its read.
    """
    repo = probe_repo(Path(__file__).resolve().parent)
    pin = taxonomy_pin_from_args(args)
    taxonomy = load_taxonomy(
        client, DATASET_BUCKET, pin, cache_dir=args.stage_dir / _TAXONOMY_CACHE
    )
    bucket, prefix = get_bucket(), get_prefix()
    source_ids = _source_ids(client, bucket, prefix, args.source_ids)
    annotations = _read_annotations(bucket, prefix, source_ids, workers=args.workers)
    included = sorted(int(sid) for sid in annotations.annotations["source_id"].unique())
    overrides = pd.read_parquet(OVERRIDES_PATH)
    _refuse_unnamed_override_labels(overrides, annotations.annotations, annotations.id2name)
    markers = read_markers(client, bucket, prefix, included, workers=args.workers)
    revisions = _revisions(markers, included)
    mappings = fetch_coralnet_label_mappings()
    labels, label_mapping = _mapped_labels(annotations.id2name, mappings, taxonomy)
    stored = stored_by_stem(list_keys(client, DATASET_BUCKET, IMAGE_PREFIX))
    scrape = scrape_tables(
        client,
        bucket,
        prefix,
        annotations.annotations,
        skipped_of(markers),
        stored,
        workers=args.workers,
        override_ids=_override_ids(overrides),
    )
    images, matches = _store_keyed(
        client, scrape.images, frozenset(stored), scrape.from_store, workers=args.workers
    )
    curated = _curated(
        images,
        scrape.points,
        overrides,
        set(pd.read_parquet(BLACKLIST_PATH, columns=["image_id"])["image_id"].astype(str)),
    )
    stage_version(
        args.stage_dir,
        repo=repo,
        client=client,
        dataset=FAMILY,
        kind="points",
        tables=DatasetTables(
            images=curated.images,
            points=curated.points,
            labels=labels,
            label_counts=curated.label_counts,
        ),
        image_store=versions.image_store(DATASET_BUCKET, FAMILY),
        etl_command=_command(args),
        source=SourceInfo(
            type=SOURCE_TYPE, uri=f"s3://{bucket}/{prefix}/", revision=max(revisions.values())
        ),
        label_mapping=label_mapping,
        dropped=dict(sorted({**scrape.dropped, **curated.dropped}.items())),
        taxonomy=pin,
        label_mappings=_label_mappings_bytes(mappings),
        copies=copy_plan(
            [row for row in curated.images.to_pylist() if row["image_id"] not in matches],
            src_bucket=bucket,
            src_key=_source_key,
            dst_prefix=IMAGE_PREFIX,
        ),
    )
    return 0
