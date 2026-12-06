"""``segdata pool seed``: split a published or staged dataset version into per-group pool parts.

Each group's images and points go to one part, rows verbatim and in version order. The labels go
to the family's label registry, with the version's pin, dropped counts and label mapping. A part
equal to its group's newest part, staged or published, reuses it, so seeding versions oldest
first adds a part only for a group that changed; a registry whose content is already staged or
published is reused. A family that holds any part an ingest made, staged or published, is not
seeded. No image is copied.
"""

from __future__ import annotations

import argparse
import io
import logging
import shlex
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from segdata_etl.common.cli_flags import pin_flags
from segdata_etl.common.stage import DEFAULT_CACHE_DIR, ETL_PACKAGE
from segdata_etl.pool.build import fetch_pool_objects
from segdata_etl.pool.selection import SelectionConfig, SelectionSource, dump_selection
from segdata_etl.pool.stage import _published, latest_registry, stage_group_part, stage_registry
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import ManifestNotFound, PublishRefused, SchemaValidationError
from segdata_spec.git import publishable_repo
from segdata_spec.layout import (
    INGEST_NAME,
    LABELS_DIR,
    cache_path,
    check_segment,
    dataset_prefix,
    image_store_segment,
    pool_labels_prefix,
    pool_prefix,
)
from segdata_spec.manifest import IngestRef, Manifest, Pin, SourceInfo, manifest_sha256
from segdata_spec.pool import IngestPart, SeedInfo, check_registry_superset, read_registry
from segdata_spec.schema import IMAGES_TABLE, LABELS_TABLE, MAX_LISTED_IDS, POINTS_TABLE
from segdata_spec.stage import read_version_tables
from segdata_spec.sync import sync_tables

logger = logging.getLogger(__name__)

SEED_SOURCE_TYPE = "segdata-seed"
# The exit code argparse gives a usage error.
USAGE_ERROR = 2


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the ``segdata pool seed`` options."""
    parser.add_argument("--dataset", required=True, help="Dataset whose version to seed")
    pin_flags(parser, "", "the version to seed")
    parser.add_argument(
        "--stage-dir", type=Path, required=True, help="Local directory the parts are staged in"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache for the synced version and pool objects; the stage dir is read first "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--family",
        help="Pool family; required when the version's image store is not images/<family>/",
    )
    parser.add_argument(
        "--selection-out", type=Path, help="Write the pinned selection YAML that reproduces it"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="List the version's groups and stage nothing"
    )
    parser.add_argument("-v", "--verbose", action="store_true")


def read_version(
    client: Any, stage_dir: Path, cache_dir: Path, pin: Pin, tables: Sequence[str]
) -> tuple[Manifest, dict[str, bytes]]:
    """Read a version's manifest and ``tables`` from the stage dir, else sync them into the cache.

    Raises:
        ManifestNotFound: The version is neither staged nor published.
        PinMismatch: The manifest differs from ``pin``.
        ChecksumMismatch: A table differs from its manifest entry.
    """
    dirs = (stage_dir, cache_dir)
    try:
        return read_version_tables(
            dirs, DATASET_BUCKET, pin.name, pin.version, pin.manifest_sha256, tables
        )
    except ManifestNotFound:
        sync_tables(client, {pin.name: pin}, cache_dir, bucket=DATASET_BUCKET)
    return read_version_tables(
        dirs, DATASET_BUCKET, pin.name, pin.version, pin.manifest_sha256, tables
    )


def _read_parquet(data: bytes) -> pa.Table:
    return pq.read_table(io.BytesIO(data))


def _family(manifest: Manifest, family: str | None) -> str | None:
    """Return ``family``, else the segment of the version's ``images/<segment>/`` store, else None."""
    if family is not None:
        return family
    try:
        return image_store_segment(manifest.image_store.prefix)
    except ValueError:
        return None


def _invalid_groups(groups: Sequence[str]) -> set[str]:
    invalid = set()
    for group in groups:
        try:
            check_segment(group, "group")
        except ValueError:
            invalid.add(group)
    return invalid


def _partition(table: pa.Table, keys: pa.ChunkedArray) -> dict[str, pa.Table]:
    """Split ``table`` into one table per value of ``keys``, keeping row order within each."""
    order = pc.sort_indices(keys)
    ordered = table.take(order)
    counts = {row["values"]: row["counts"] for row in pc.value_counts(keys).to_pylist()}
    parts: dict[str, pa.Table] = {}
    offset = 0
    for key in sorted(counts):
        parts[key] = ordered.slice(offset, counts[key])
        offset += counts[key]
    return parts


def _split_by_group(images: pa.Table, points: pa.Table | None) -> dict[str, dict[str, pa.Table]]:
    """Split a version's images, and points when given, into one table set per image group.

    Raises:
        SchemaValidationError: A point names an image_id that is not in ``images``.
    """
    by_group = _partition(images, images.column("group"))
    if points is None:
        return {group: {IMAGES_TABLE: part} for group, part in by_group.items()}
    position = pc.index_in(points.column("image_id"), value_set=images.column("image_id"))
    if position.null_count:
        orphans = points.column("image_id").filter(pc.is_null(position)).unique().to_pylist()
        raise SchemaValidationError(
            f"points name image_ids {sorted(orphans)[:MAX_LISTED_IDS]} that are not in "
            f"{IMAGES_TABLE}"
        )
    point_groups = images.column("group").take(position)
    points_by_group = _partition(points, point_groups)
    empty = points.slice(0, 0)
    return {
        group: {IMAGES_TABLE: part, POINTS_TABLE: points_by_group.get(group, empty)}
        for group, part in by_group.items()
    }


def _staged_registry_refs(stage_dir: Path, family: str) -> list[tuple[str, str]]:
    root = cache_path(stage_dir, DATASET_BUCKET, f"{pool_prefix(family)}{LABELS_DIR}/")
    return [
        (path.parent.name, manifest_sha256(path.read_bytes()))
        for path in sorted(root.glob(f"*/{INGEST_NAME}"))
    ]


def _previous_labels(client: Any, stage_dir: Path, cache_dir: Path, family: str) -> pa.Table | None:
    """Return the labels of the family's newest staged or published registry, or None."""
    refs = _staged_registry_refs(stage_dir, family)
    published = latest_registry(client, DATASET_BUCKET, family)
    if published is not None:
        fetch_pool_objects(
            client, stage_dir, cache_dir, pool_labels_prefix(family, published[0]), published[1]
        )
        refs.append(published)
    registries = [
        read_registry((stage_dir, cache_dir), DATASET_BUCKET, family, ingest, sha)
        for ingest, sha in refs
    ]
    if not registries:
        return None
    _, blobs = max(registries, key=lambda item: item[0].created_at)
    return _read_parquet(blobs[LABELS_TABLE])


def _refuse_ingested_family(client: Any, stage_dir: Path, family: str) -> None:
    """Refuse to seed a family that holds a part whose source is not a seed, staged or published.

    Raises:
        PublishRefused: A staged or published part of ``family`` was not made by a seed.
    """
    root = cache_path(stage_dir, DATASET_BUCKET, pool_prefix(family))
    staged = [
        IngestPart.model_validate_json(path.read_bytes())
        for path in sorted(root.glob(f"*/*/{INGEST_NAME}"))
        if path.parent.parent.name != LABELS_DIR
    ]
    published, _ = _published(client, DATASET_BUCKET, family)
    ingested = sorted(
        f"{part.group}/{part.ingest_id}"
        for part in [*staged, *(part for part, _ in published)]
        if part.source.type != SEED_SOURCE_TYPE
    )
    if ingested:
        raise PublishRefused(
            f"pool {family} already holds ingest parts {ingested[:MAX_LISTED_IDS]}; "
            "a seed would hide them"
        )


def _seed_source(pin: Pin) -> SourceInfo:
    uri = f"s3://{DATASET_BUCKET}/{dataset_prefix(pin.name, pin.version)}"
    return SourceInfo(type=SEED_SOURCE_TYPE, uri=uri, revision=pin.manifest_sha256)


def _selection_config(
    manifest: Manifest, family: str, refs: Sequence[IngestRef], labels_ingest: str
) -> SelectionConfig:
    """Return the pinned selection that resolves ``refs`` and ``labels_ingest`` as ``manifest``."""
    return SelectionConfig(
        dataset=manifest.dataset,
        family=family,
        kind=manifest.kind,
        policy="pinned",
        pinned={ref.group: ref.ingest_id for ref in refs},
        labels_ingest=labels_ingest,
        taxonomy=manifest.taxonomy,
        label_mode="identity",
        source=SelectionSource(
            type=manifest.source.type,
            citation=manifest.source.citation,
            license=manifest.source.license,
        ),
    )


def _command_line(args: argparse.Namespace) -> str:
    parts = ["segdata", "pool", "seed", "--dataset", args.dataset]
    parts += ["--version", args.version, "--manifest-sha256", args.manifest_sha256]
    parts += ["--stage-dir", str(args.stage_dir)]
    if args.family is not None:
        parts += ["--family", args.family]
    return shlex.join(parts)


def _report_groups(groups: Sequence[str], invalid: set[str]) -> None:
    for group in groups:
        print(f"{group} (invalid key segment)" if group in invalid else group)


def _stage_seed(
    client: Any,
    args: argparse.Namespace,
    manifest: Manifest,
    family: str,
    parts: Mapping[str, Mapping[str, pa.Table]],
    labels: pa.Table,
    pin: Pin,
) -> tuple[list[IngestRef], str]:
    """Stage every group's part, then the registry; return the part refs and the registry id."""
    repo = publishable_repo(Path(__file__).resolve().parent)
    source, command = _seed_source(pin), _command_line(args)
    refs = [
        stage_group_part(
            client,
            args.stage_dir,
            bucket=DATASET_BUCKET,
            family=family,
            group=group,
            kind=manifest.kind,
            part_tables=tables,
            image_store=manifest.image_store,
            source=source,
            etl_package=ETL_PACKAGE,
            etl_command=command,
            repo=repo,
        )[0]
        for group, tables in sorted(parts.items())
    ]
    labels_ingest, _ = stage_registry(
        client,
        args.stage_dir,
        bucket=DATASET_BUCKET,
        family=family,
        labels=labels,
        source=source,
        etl_package=ETL_PACKAGE,
        etl_command=command,
        label_mapping=manifest.label_mapping,
        seed=SeedInfo(pin=pin, dropped=manifest.stats.dropped),
        repo=repo,
    )
    return refs, labels_ingest


def run(args: argparse.Namespace, client: Any) -> int:
    """Seed the pool from one version; with ``--dry-run``, list its groups and stage nothing.

    Every group is checked to be a lowercase key segment, and the labels to extend the family's
    newest staged or published registry, before anything is staged.

    Returns:
        0 on success; 1 when a dry run finds an invalid group; 2 when the version's image store is
        not ``images/<segment>/`` and no ``--family`` is given.

    Raises:
        FileNotFoundError: No repo root holding ``uv.lock`` is found.
        PublishRefused: The git tree is dirty or unpushed, or the family holds a staged or
            published part that an ingest made; nothing is staged.
        ValueError: The family or a group is not a lowercase key segment; nothing is staged.
        SchemaValidationError: A point names an image outside the version, or the labels do not
            extend the family's newest registry; nothing is staged.
        ManifestNotFound: The version is neither staged nor published.
        PinMismatch: The version's manifest differs from its pin.
        ChecksumMismatch: A table differs from its manifest entry.
    """
    pin = Pin(name=args.dataset, version=args.version, manifest_sha256=args.manifest_sha256)
    manifest, blobs = read_version(
        client, args.stage_dir, args.cache_dir, pin, (IMAGES_TABLE, POINTS_TABLE, LABELS_TABLE)
    )
    family = _family(manifest, args.family)
    if family is None:
        print(
            f"segdata pool seed: error: image store {manifest.image_store.prefix!r} is not "
            "images/<family>/; pass --family",
            file=sys.stderr,
        )
        return USAGE_ERROR
    check_segment(family, "family")
    images = _read_parquet(blobs[IMAGES_TABLE])
    points = _read_parquet(blobs[POINTS_TABLE]) if POINTS_TABLE in blobs else None
    parts = _split_by_group(images, points)
    groups = sorted(parts)
    invalid = _invalid_groups(groups)
    if args.dry_run:
        _report_groups(groups, invalid)
        return 1 if invalid else 0
    if invalid:
        raise ValueError(f"groups {sorted(invalid)} are not lowercase key segments")
    labels = _read_parquet(blobs[LABELS_TABLE])
    previous = _previous_labels(client, args.stage_dir, args.cache_dir, family)
    if previous is not None:
        check_registry_superset(previous, labels)
    _refuse_ingested_family(client, args.stage_dir, family)
    refs, labels_ingest = _stage_seed(client, args, manifest, family, parts, labels, pin)
    if args.selection_out is not None:
        config = _selection_config(manifest, family, refs, labels_ingest)
        args.selection_out.write_text(dump_selection(config))
    logger.info("seeded %s %s into pool %s: %d parts", pin.name, pin.version, family, len(refs))
    return 0
