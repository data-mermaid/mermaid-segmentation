"""``segdata version build``: stage a schema_version 2 dataset version resolved from pool parts.

The committed selection names the parts and the label registry. They are read from the stage dir,
else fetched into the cache, and resolved into the version's tables. Every image key is pooled, so
the version stages no copy or upload plan.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from segdata_etl.common.stage import DEFAULT_CACHE_DIR, stage_version
from segdata_etl.pool.selection import (
    SelectionConfig,
    parse_selection,
    resolve_labels_ingest,
    resolve_selection,
    selection_record,
)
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
    SourceInfo,
    check_file_entry,
)
from segdata_spec.pool import IngestPart, read_part, read_registry, resolve_tables
from segdata_spec.s3 import get_bytes
from segdata_spec.schema import LABELS_TABLE, DatasetTables, count_labels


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


def _sum_dropped(parts: Sequence[IngestPart]) -> dict[str, int]:
    total: Counter[str] = Counter()
    for part in parts:
        total.update(part.stats.dropped)
    return dict(sorted(total.items()))


def _resolve(
    client: Any,
    stage_dir: Path,
    cache_dir: Path,
    cfg: SelectionConfig,
    refs: Sequence[IngestRef],
    labels_ref: tuple[str, str],
) -> _Resolved:
    """Fetch and read the parts and the registry, and resolve the version's tables."""
    if cfg.kind != "points":
        raise ValueError("version build resolves points selections only")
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
    registry, registry_blobs = read_registry(
        dirs, DATASET_BUCKET, cfg.family, labels_id, labels_sha
    )
    images, points, labels = resolve_tables(
        parts, _read_parquet(registry_blobs[LABELS_TABLE]), cfg.kind
    )
    if points is None:
        raise SchemaValidationError("a points selection resolved no points table")
    return _Resolved(
        tables=DatasetTables(
            images=images, points=points, labels=labels, label_counts=count_labels(points)
        ),
        image_store=parts[0][0].image_store,
        dropped=_sum_dropped([part for part, _ in parts]),
        label_mapping=registry.label_mapping,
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
        PublishRefused: The git tree is dirty or unpushed, or the selection file is not committed;
            nothing is staged.
        pydantic.ValidationError: The selection YAML has an unknown, missing or invalid key.
        ManifestNotFound: A selected part or the label registry is not published.
        PinMismatch: A part's or the registry's ``ingest.json`` differs from its ref.
        ChecksumMismatch: A part or registry file differs from its ``ingest.json`` entry.
        SchemaValidationError: The selection resolves no part, the parts disagree, or the tables
            fail their schema.
        ValueError: The selection is not of kind points.
    """
    here = Path(__file__).resolve().parent
    repo = publishable_repo(here)
    root = spec_git.find_repo_root(here)
    data = args.selection.read_bytes()
    cfg = parse_selection(data)
    selection = selection_record(root, repo.git, args.selection, data, cfg.policy)
    refs = resolve_selection(cfg, client)
    labels_ref = resolve_labels_ingest(cfg, client)
    resolved = _resolve(client, args.stage_dir, args.cache_dir, cfg, refs, labels_ref)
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
