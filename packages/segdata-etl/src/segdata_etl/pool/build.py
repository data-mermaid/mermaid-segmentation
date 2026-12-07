"""``segdata version build``: stage a schema_version 2 dataset version resolved from pool parts.

The committed selection names the parts and the label registry. They are read from the stage dir,
else fetched into the cache, and resolved into the version's tables. A selection with ``curate``
then applies its annotation overrides and image blacklist, and a ``mapped`` selection maps the
registry's labels by its label-mapping snapshot onto its pinned taxonomy. Every image key is
pooled, so the version stages no copy or upload plan.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shlex
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from segdata_etl.common.stage import DEFAULT_CACHE_DIR, stage_version
from segdata_etl.datasets.coralnet.curate.build import curate_frames
from segdata_etl.label_maps.coralnet_api import (
    CoralNetLabelMappings,
    api_labels,
    load_coralnet_label_mappings,
)
from segdata_etl.pool.selection import (
    SEED_SOURCE_TYPE,
    SelectionConfig,
    SelectionCurate,
    parse_selection,
    resolve_labels_ingest,
    resolve_selection,
    selection_record,
)
from segdata_etl.pool.stage import published_ingests
from segdata_spec import DATASET_BUCKET
from segdata_spec import git as spec_git
from segdata_spec.errors import PinMismatch, SchemaValidationError
from segdata_spec.git import publishable_repo
from segdata_spec.layout import (
    INGEST_NAME,
    cache_path,
    pool_labels_prefix,
    pool_part_prefix,
    pool_prefix,
)
from segdata_spec.manifest import (
    FileEntry,
    ImageStore,
    IngestRef,
    LabelMapping,
    Pin,
    SourceInfo,
    check_file_entry,
)
from segdata_spec.pool import (
    IngestPart,
    LabelRegistry,
    SeedInfo,
    read_part,
    read_registry,
    resolve_label_counts,
    resolve_tables,
)
from segdata_spec.read import open_taxonomy
from segdata_spec.s3 import get_bytes
from segdata_spec.schema import LABELS_TABLE, DatasetTables, count_labels
from segdata_spec.sync import require_published_taxonomy, sync_tables


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the ``segdata version build`` options."""
    parser.add_argument(
        "--selection", type=Path, required=True, help="Committed selection YAML to resolve"
    )
    parser.add_argument(
        "--stage-dir", type=Path, required=True, help="Local directory the version is staged in"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache for the fetched pool objects; the stage dir is read first "
        "(default: %(default)s)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")


def _write_atomic(path: Path, data: bytes) -> None:
    """Write via a temp file in the same directory so a reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _cached(cache_dir: Path, key: str) -> tuple[Path, bytes | None]:
    """Return the cache path of ``key`` and its cached bytes, None when not cached."""
    path = cache_path(cache_dir, DATASET_BUCKET, key)
    return path, path.read_bytes() if path.is_file() else None


def fetch_pool_objects(
    client: Any, stage_dir: Path, cache_dir: Path, prefix: str, sha256: str
) -> None:
    """Fetch the ``ingest.json`` under ``prefix`` and the files it lists into ``cache_dir``.

    Nothing is fetched when ``stage_dir`` holds the ``ingest.json``, or for a file already cached.
    Each download is checked before it is cached, and ``ingest.json`` is cached last.

    Raises:
        PinMismatch: The ``ingest.json`` sha256 differs from ``sha256``.
        ChecksumMismatch: A downloaded file differs from its ``ingest.json`` entry.
        botocore.exceptions.ClientError: A GET failed, including a missing object.
    """
    if cache_path(stage_dir, DATASET_BUCKET, prefix + INGEST_NAME).is_file():
        return
    ingest_path, data = _cached(cache_dir, prefix + INGEST_NAME)
    if data is None:
        data = get_bytes(client, DATASET_BUCKET, prefix + INGEST_NAME)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise PinMismatch(f"s3://{DATASET_BUCKET}/{prefix}{INGEST_NAME} does not match its ref")
    for name, raw in json.loads(data)["files"].items():
        path, cached = _cached(cache_dir, prefix + name)
        if cached is None:
            blob = get_bytes(client, DATASET_BUCKET, prefix + name)
            check_file_entry(
                FileEntry.model_validate(raw), blob, f"s3://{DATASET_BUCKET}/{prefix}{name}"
            )
            _write_atomic(path, blob)
    if not ingest_path.is_file():
        _write_atomic(ingest_path, data)


def _read_parquet(data: bytes) -> pa.Table:
    return pq.read_table(io.BytesIO(data))


@dataclass(frozen=True)
class _Resolved:
    """A selection's resolved tables, with what the manifest records about its parts."""

    tables: DatasetTables
    image_store: ImageStore
    dropped: dict[str, int]
    label_mapping: LabelMapping | None


def _is_seed_part(part: IngestPart, seed: SeedInfo) -> bool:
    return part.source.type == SEED_SOURCE_TYPE and part.source.revision == seed.pin.manifest_sha256


def _seed_drops(
    client: Any, family: str, parts: Sequence[IngestPart], registry: LabelRegistry
) -> dict[str, int]:
    """Return the registry seed's dropped counts when ``parts`` are exactly its seed parts.

    The published parts are read only when the registry has a seed and every selected part is a
    seed part of the seed's version. The counts are returned when the published seed parts of
    that version are the selected parts, by group and ingest_id; any other selection gets {}.
    """
    seed = registry.seed
    if seed is None or not all(_is_seed_part(part, seed) for part in parts):
        return {}
    published, _ = published_ingests(client, DATASET_BUCKET, family)
    seed_parts = {(p.group, p.ingest_id) for p, _ in published if _is_seed_part(p, seed)}
    return seed.dropped if seed_parts == {(p.group, p.ingest_id) for p in parts} else {}


def _sum_dropped(parts: Sequence[IngestPart], seed_dropped: dict[str, int]) -> dict[str, int]:
    """Sum the parts' dropped counts and ``seed_dropped``, sorted by key."""
    total: Counter[str] = Counter(seed_dropped)
    for part in parts:
        total.update(part.stats.dropped)
    return dict(sorted(total.items()))


def _check_registry_taxonomy(cfg: SelectionConfig, registry: LabelRegistry) -> None:
    """Refuse an identity selection whose taxonomy differs from its registry's.

    A registry that records no taxonomy is not checked.

    Raises:
        ValueError: Both name a taxonomy and the pins differ.
    """
    if (
        cfg.label_mode == "identity"
        and registry.taxonomy is not None
        and registry.taxonomy != cfg.taxonomy
    ):
        selected = "none" if cfg.taxonomy is None else cfg.taxonomy.model_dump_json()
        raise ValueError(
            f"label registry {registry.ingest_id} pins taxonomy "
            f"{registry.taxonomy.model_dump_json()}; the identity selection pins {selected}"
        )


def _resolve(
    client: Any,
    stage_dir: Path,
    cache_dir: Path,
    cfg: SelectionConfig,
    refs: Sequence[IngestRef],
    labels_ref: tuple[str, str],
) -> _Resolved:
    """Fetch and read the parts and the registry, and resolve the version's tables.

    A points version counts its labels from its points; a dense version takes its parts' counts.
    The version's dropped counts sum its parts', plus the registry seed's when the selected parts
    are exactly the pool's published seed parts of the seed's version.
    """
    if not refs:
        raise SchemaValidationError(f"selection for {cfg.dataset} resolves no pool part")
    dirs = (stage_dir, cache_dir)
    for ref in refs:
        prefix = pool_part_prefix(cfg.family, ref.group, ref.ingest_id)
        fetch_pool_objects(client, stage_dir, cache_dir, prefix, ref.sha256)
    labels_id, labels_sha = labels_ref
    fetch_pool_objects(
        client, stage_dir, cache_dir, pool_labels_prefix(cfg.family, labels_id), labels_sha
    )
    read = [read_part(dirs, DATASET_BUCKET, cfg.family, ref) for ref in refs]
    parts = [(part, {n: _read_parquet(b) for n, b in blobs.items()}) for part, blobs in read]
    selected = [part for part, _ in parts]
    registry, registry_blobs = read_registry(
        dirs, DATASET_BUCKET, cfg.family, labels_id, labels_sha
    )
    _check_registry_taxonomy(cfg, registry)
    images, points, labels = resolve_tables(
        parts, _read_parquet(registry_blobs[LABELS_TABLE]), cfg.kind
    )
    if cfg.kind == "dense":
        label_counts = resolve_label_counts(parts)
    elif points is None:
        raise SchemaValidationError("a points selection resolved no points table")
    else:
        label_counts = count_labels(points)
    return _Resolved(
        tables=DatasetTables(
            images=images, points=points, labels=labels, label_counts=label_counts
        ),
        image_store=parts[0][0].image_store,
        dropped=_sum_dropped(selected, _seed_drops(client, cfg.family, selected, registry)),
        label_mapping=registry.label_mapping,
    )


def _check_override_keys(images: pd.DataFrame, overrides: pd.DataFrame) -> None:
    """Refuse when an overridden image's key carries a ``~<crc8>`` suffix.

    The suffix marks an image whose bytes changed after the overrides were authored, and the
    overrides record no dimensions to check them against.

    Raises:
        ValueError: An overridden image has a suffixed key; the message lists those keys.
    """
    overridden = images[images["image_id"].isin(set(overrides["image_id"].astype(str)))]
    suffixed = sorted(k for k in overridden["key"] if "~" in PurePosixPath(k).stem)
    if suffixed:
        raise ValueError(f"overrides name images whose bytes changed since: {suffixed}")


def _curated(resolved: _Resolved, overrides: pd.DataFrame, blacklist_ids: set[str]) -> _Resolved:
    """Apply ``overrides`` and drop the ``blacklist_ids`` images, adding the curation drops.

    Raises:
        ValueError: An overridden image has a suffixed key.
        SchemaValidationError: The resolved tables hold no points table.
    """
    points = resolved.tables.points
    if points is None:
        raise SchemaValidationError("a curated selection resolved no points table")
    images = resolved.tables.images.to_pandas()
    _check_override_keys(images, overrides)
    curated = curate_frames(images, points.to_pandas(), overrides, blacklist_ids)
    dropped = Counter(resolved.dropped)
    dropped.update(curated.dropped)
    return replace(
        resolved,
        tables=replace(
            resolved.tables,
            images=curated.images,
            points=curated.points,
            label_counts=curated.label_counts,
        ),
        dropped=dict(sorted(dropped.items())),
    )


def _read_curate(root: Path, curate: SelectionCurate) -> tuple[pd.DataFrame, set[str]]:
    """Return the overrides and the blacklisted image ids at the repo-relative ``curate`` paths."""
    blacklist = pd.read_parquet(root / curate.blacklist, columns=["image_id"])
    return pd.read_parquet(root / curate.overrides), set(blacklist["image_id"].astype(str))


def _id_to_name(labels: pa.Table) -> dict[int, str | None]:
    """``label_id -> name`` of a ``labels.parquet``, with the empty-string name read as None."""
    ids = labels.column("label_id").to_pylist()
    names = labels.column("name").to_pylist()
    return {int(i): (n or None) for i, n in zip(ids, names, strict=True)}


def _mapped(
    resolved: _Resolved,
    mappings: CoralNetLabelMappings,
    taxonomy_ids: tuple[set[str], set[str]],
    path: str,
    git_ref: str,
) -> _Resolved:
    """Map the resolved labels by ``mappings``, recording the snapshot's path and commit.

    Args:
        resolved: The resolved tables, whose labels are the registry's.
        mappings: The label-mapping snapshot's rows.
        taxonomy_ids: The pinned taxonomy's benthic attribute ids and growth form ids.
        path: The snapshot's repo-relative path.
        git_ref: The commit the snapshot is read at.

    Raises:
        ValueError: A mapped benthic attribute or growth form is absent from the taxonomy.
    """
    labels, mapping = api_labels(_id_to_name(resolved.tables.labels), mappings, *taxonomy_ids)
    return replace(
        resolved,
        tables=replace(resolved.tables, labels=labels),
        label_mapping=mapping.model_copy(update={"path": path, "git_ref": git_ref}),
    )


def _taxonomy_ids(client: Any, cache_dir: Path, pin: Pin) -> tuple[set[str], set[str]]:
    """Sync the pinned taxonomy into ``cache_dir``; return its benthic attribute and growth form ids.

    Raises:
        PublishRefused: The taxonomy pin is not published.
    """
    require_published_taxonomy(client, DATASET_BUCKET, pin)
    sync_tables(client, {}, cache_dir, bucket=DATASET_BUCKET, taxonomy=pin)
    taxonomy = open_taxonomy(cache_dir, DATASET_BUCKET, pin)
    return (
        set(taxonomy.benthic_attributes.column("id").to_pylist()),
        set(taxonomy.growth_forms.column("id").to_pylist()),
    )


def _command_line(args: argparse.Namespace) -> str:
    return shlex.join(
        [
            "segdata",
            "version",
            "build",
            "--selection",
            str(args.selection),
            "--stage-dir",
            str(args.stage_dir),
        ]
    )


def run(args: argparse.Namespace, client: Any) -> int:
    """Stage the version the committed selection resolves; print its version and sha256.

    Raises:
        FileNotFoundError: No repo root holding ``uv.lock`` is found.
        PublishRefused: The git tree is dirty or unpushed, the selection file or a file it names
            is not committed, or the taxonomy pin is not published; nothing is staged.
        pydantic.ValidationError: The selection YAML has an unknown, missing or invalid key.
        ManifestNotFound: A selected part or the label registry is not published.
        PinMismatch: A part's or the registry's ``ingest.json`` differs from its ref, or the
            label-mapping snapshot's bytes differ from the selection's sha256.
        ChecksumMismatch: A part or registry file differs from its ``ingest.json`` entry.
        SchemaValidationError: The selection resolves no part, the parts disagree, or the tables
            fail their schema.
        ValueError: A pinned group is excluded, an identity selection's taxonomy differs from
            its registry's, an overridden image has a suffixed key, the label-mapping snapshot's
            records differ from its sha256, or a mapped label is absent from the pinned taxonomy;
            nothing is staged.
    """
    here = Path(__file__).resolve().parent
    repo = publishable_repo(here)
    root = spec_git.find_repo_root(here)
    data = args.selection.read_bytes()
    cfg = parse_selection(data)
    selection = selection_record(root, repo.git, args.selection, data, cfg)
    refs = resolve_selection(cfg, client, root)
    labels_ref = resolve_labels_ingest(cfg, client)
    resolved = _resolve(client, args.stage_dir, args.cache_dir, cfg, refs, labels_ref)
    if cfg.curate is not None:
        resolved = _curated(resolved, *_read_curate(root, cfg.curate))
    if cfg.label_mapping is not None and cfg.taxonomy is not None:
        resolved = _mapped(
            resolved,
            load_coralnet_label_mappings(root / cfg.label_mapping.path),
            _taxonomy_ids(client, args.cache_dir, cfg.taxonomy),
            cfg.label_mapping.path,
            selection.git_sha,
        )
    stage_version(
        args.stage_dir,
        repo=repo,
        client=client,
        dataset=cfg.dataset,
        kind=cfg.kind,
        tables=resolved.tables,
        image_store=resolved.image_store,
        etl_command=_command_line(args),
        source=SourceInfo(
            type=cfg.source.type,
            uri=f"s3://{DATASET_BUCKET}/{pool_prefix(cfg.family)}",
            revision=selection.sha256,
            citation=cfg.source.citation,
            license=cfg.source.license,
        ),
        label_mapping=resolved.label_mapping,
        dropped=resolved.dropped,
        taxonomy=cfg.taxonomy,
        pool=cfg.family,
        ingests=refs,
        labels_ingest=labels_ref[0],
        selection=selection,
    )
    return 0
