"""Local staging of uniform-format dataset versions: where they live and what they are named.

``segdata_spec.stage`` writes a version to disk; ``segdata publish`` uploads the staged tree write-once.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any, Literal

from segdata_etl.common.copy_plan import (
    COPIES_NAME,
    UPLOADS_NAME,
    StagedFile,
    copies_bytes,
    uploads_bytes,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import RepoState
from segdata_spec.layout import cache_path, dataset_prefix, taxonomy_prefix
from segdata_spec.manifest import (
    ImageStore,
    LabelMapping,
    Manifest,
    Pin,
    SourceInfo,
    TaxonomyManifest,
)
from segdata_spec.schema import DatasetTables, TaxonomyTables
from segdata_spec.stage import stage_dataset, stage_taxonomy

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path("outputs") / "segdata-cache"
ETL_PACKAGE = "segdata-etl"

_SHA_LENGTH = 7


def next_free_version(
    stage_root: Path, bucket: str, prefix_for: Callable[[str], str], *, git_sha: str, client: Any
) -> str:
    """Return ``YYYYMMDD-<sha7>``, with ``-2``, ``-3``, ... appended until the version is free.

    ``prefix_for(version)`` is the version's folder prefix, e.g. ``datasets/<ds>/<version>/``. A version is
    taken when its staged dir exists under ``stage_root`` or when any object exists under its prefix in
    ``bucket``, which includes a half-published version. The date is the current UTC date.
    """
    base = f"{datetime.now(UTC).date():%Y%m%d}-{git_sha[:_SHA_LENGTH]}"

    def taken(candidate: str) -> bool:
        prefix = prefix_for(candidate)
        if cache_path(stage_root, bucket, prefix).exists():
            return True
        return bool(client.list_objects_v2(Bucket=bucket, Prefix=prefix, MaxKeys=1).get("Contents"))

    candidate, counter = base, 1
    while taken(candidate):
        counter += 1
        candidate = f"{base}-{counter}"
    return candidate


@dataclass(frozen=True)
class StagedVersion:
    """A version staged on disk: its dataset (or taxonomy) name, version, manifest and manifest sha256."""

    dataset: str
    version: str
    manifest: Manifest | TaxonomyManifest
    sha256: str


def _report(staged: StagedVersion, detail: str) -> None:
    logger.info("staged %s %s%s", staged.dataset, staged.version, detail)
    print(f"version: {staged.version}\nmanifest_sha256: {staged.sha256}")


def stage_version(
    stage_dir: Path,
    *,
    repo: RepoState,
    client: Any,
    dataset: str,
    kind: Literal["points", "dense"],
    tables: DatasetTables,
    image_store: ImageStore,
    etl_command: str,
    source: SourceInfo,
    label_mapping: LabelMapping | None,
    dropped: Mapping[str, int] | None,
    taxonomy: Pin | None,
    label_mappings: bytes | None = None,
    copies: Sequence[Mapping[str, Any]] = (),
    uploads: Sequence[StagedFile] = (),
) -> StagedVersion:
    """Name, stage and report a schema version 1 dataset version.

    The version is the first free name against ``stage_dir`` and the bucket (``client``). Prints
    ``version:`` and ``manifest_sha256:``. ``tables`` are staged as given: the caller supplies a points version's
    ``label_counts``. ``copies`` and ``uploads`` are written as the
    version's ``copies.jsonl`` and ``uploads.jsonl``, each when non-empty, after the tables pass validation and before the manifest, so a version with a manifest always has its plan; the bytes of
    ``uploads`` are already staged by the caller. ``label_mappings`` is staged as
    ``label_mappings.json``.

    Raises:
        SchemaValidationError: A table fails its schema or the cross-table rules.
        PublishRefused: The version is already staged.
        ObjectExists: A staged table exists with other bytes.
    """
    version = next_free_version(
        stage_dir,
        DATASET_BUCKET,
        partial(dataset_prefix, dataset),
        git_sha=repo.git.sha,
        client=client,
    )
    plans = {
        **({COPIES_NAME: copies_bytes(copies)} if copies else {}),
        **({UPLOADS_NAME: uploads_bytes(uploads)} if uploads else {}),
    }
    manifest, sha = stage_dataset(
        stage_dir,
        bucket=DATASET_BUCKET,
        dataset=dataset,
        version=version,
        kind=kind,
        tables=tables,
        image_store=image_store,
        etl_package=ETL_PACKAGE,
        etl_command=etl_command,
        source=source,
        label_mapping=label_mapping,
        dropped=dropped,
        taxonomy=taxonomy,
        label_mappings=label_mappings,
        unlisted_files=plans,
        repo=repo,
    )
    staged = StagedVersion(dataset=dataset, version=version, manifest=manifest, sha256=sha)
    _report(staged, f": {manifest.stats.n_images} images, dropped {dict(dropped or {})}")
    return staged


def stage_taxonomy_version(
    stage_dir: Path,
    *,
    repo: RepoState,
    client: Any,
    name: str,
    tables: TaxonomyTables,
    etl_command: str,
    source: SourceInfo,
) -> StagedVersion:
    """Name, stage and report a taxonomy version; ``StagedVersion.dataset`` holds the taxonomy name.

    The version is the first free name against ``stage_dir`` and the bucket (``client``).

    Raises:
        SchemaValidationError: A table fails its schema, ids repeat in a
            table, a ``parent_id`` is not a benthic attribute id, or the parent graph holds a cycle.
        PublishRefused: The version is already staged.
        ObjectExists: A staged table exists with other bytes.
    """
    version = next_free_version(
        stage_dir,
        DATASET_BUCKET,
        partial(taxonomy_prefix, name),
        git_sha=repo.git.sha,
        client=client,
    )
    manifest, sha = stage_taxonomy(
        stage_dir,
        bucket=DATASET_BUCKET,
        name=name,
        version=version,
        tables=tables,
        etl_package=ETL_PACKAGE,
        etl_command=etl_command,
        source=source,
        repo=repo,
    )
    staged = StagedVersion(dataset=name, version=version, manifest=manifest, sha256=sha)
    _report(staged, "")
    return staged
