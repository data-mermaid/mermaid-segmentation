"""Stage dataset and taxonomy versions and pool parts as local files, the manifest last.

A version's tables are written before ``manifest.json``. A new pool part or label registry is
written in a temporary folder under ``<stage_dir>/.staging/`` and moved into place whole, so a
crash never leaves a part or registry folder without its ``ingest.json``.

``segdata promote`` is the only code that uploads a staged version to S3.
"""

from __future__ import annotations

import hashlib
import io
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from segdata_spec.errors import (
    ManifestNotFound,
    ObjectExists,
    PinMismatch,
    PublishRefused,
    SchemaValidationError,
)
from segdata_spec.features import check_index, extractor_identity, feature_store_name
from segdata_spec.git import Publishable, refuse_unpublished
from segdata_spec.layout import (
    FEATURE_INDEX_NAME,
    INGEST_NAME,
    MANIFEST_NAME,
    cache_path,
    dataset_prefix,
    feature_set_prefix,
    pool_labels_prefix,
    pool_part_prefix,
    taxonomy_prefix,
)
from segdata_spec.manifest import (
    DiffFromParent,
    EtlInfo,
    FeatureSetManifest,
    FeatureSetPin,
    FeatureSetStats,
    FileEntry,
    ImageStore,
    IngestRef,
    LabelMapping,
    Manifest,
    ParentRef,
    Pin,
    RegistryRef,
    Selection,
    SourceInfo,
    Stats,
    TaxonomyManifest,
    check_file_entry,
    dump_manifest,
    manifest_sha256,
)
from segdata_spec.pool import (
    IngestPart,
    LabelRegistry,
    PartStats,
    SeedInfo,
    content_sha256,
    ingest_id,
    registry_content_sha256,
)
from segdata_spec.schema import (
    DATASET_TABLES,
    FEATURE_INDEX_SCHEMA,
    IMAGES_TABLE,
    LABEL_COUNTS_TABLE,
    LABELS_SCHEMA,
    LABELS_TABLE,
    POINTS_SCHEMA,
    POINTS_TABLE,
    TAXONOMY_TABLES,
    DatasetTables,
    TaxonomyTables,
    _check_labels,
    conform,
    validate_dataset_tables,
    validate_taxonomy_tables,
)


def table_bytes(table: pa.Table) -> bytes:
    """Serialise to parquet; the same table always yields the same bytes."""
    sink = io.BytesIO()
    pq.write_table(table, sink, compression="zstd")
    return sink.getvalue()


def _conform_all(
    tables: Mapping[str, pa.Table], schemas: Mapping[str, pa.Schema]
) -> dict[str, pa.Table]:
    return {name: conform(table, schemas[name]) for name, table in tables.items()}


def _file_entries(
    tables: Mapping[str, pa.Table], blobs: Mapping[str, bytes]
) -> dict[str, FileEntry]:
    return {
        name: FileEntry(
            sha256=hashlib.sha256(blobs[name]).hexdigest(),
            bytes=len(blobs[name]),
            rows=table.num_rows,
        )
        for name, table in tables.items()
    }


def _atomic_write(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` through a temporary file in the same directory, never replacing.

    Raises:
        FileExistsError: ``path`` exists; it is left untouched.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.link(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def _write_new(path: Path, data: bytes) -> None:
    """Write ``data`` once; an existing file with identical bytes counts as already written."""
    try:
        _atomic_write(path, data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ObjectExists(f"{path} already exists with different bytes") from None


def refuse_if_staged(version_dir: Path) -> None:
    """Refuse a version directory that already holds a manifest.

    Raises:
        PublishRefused: ``version_dir`` holds a manifest.
    """
    if (version_dir / MANIFEST_NAME).exists():
        raise PublishRefused(f"{version_dir / MANIFEST_NAME} is already staged")


def _write_version(
    version_dir: Path,
    blobs: Mapping[str, bytes],
    manifest_bytes: bytes,
    manifest_name: str = MANIFEST_NAME,
) -> None:
    for name, data in blobs.items():
        _write_new(version_dir / name, data)
    _write_new(version_dir / manifest_name, manifest_bytes)


def _write_ingest(
    stage_dir: Path, ingest_dir: Path, blobs: Mapping[str, bytes], ingest_bytes: bytes
) -> None:
    """Write a pool part's or registry's tables and ``ingest.json`` into ``ingest_dir`` at once.

    A new ``ingest_dir`` is filled in a temporary folder under ``<stage_dir>/.staging/`` and
    renamed into place. An existing one is written file by file like a version, adopting files
    with identical bytes.
    """
    if ingest_dir.exists():
        _write_version(ingest_dir, blobs, ingest_bytes, INGEST_NAME)
        return
    scratch = stage_dir / ".staging"
    scratch.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(dir=scratch, prefix=f"{ingest_dir.name}."))
    _write_version(tmp, blobs, ingest_bytes, INGEST_NAME)
    ingest_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp.rename(ingest_dir)


def _etl_info(package: str, command: str, repo: Publishable) -> EtlInfo:
    refuse_unpublished(repo.git)
    return EtlInfo(
        package=package,
        command=command,
        git_sha=repo.git.sha,
        git_dirty=False,
        uv_lock_sha256=repo.uv_lock_sha256,
    )


def _dataset_stats(tables: Mapping[str, pa.Table], dropped: Mapping[str, int]) -> Stats:
    images = tables[IMAGES_TABLE]
    points = tables.get(POINTS_TABLE)
    return Stats(
        n_images=images.num_rows,
        n_points=points.num_rows if points is not None else 0,
        n_groups=pc.count_distinct(images.column("group")).as_py(),
        image_bytes=pc.sum(images.column("size")).as_py() or 0,
        dropped=dict(dropped),
    )


def _anti_count(left: pa.Table, right: pa.Table, keys: list[str]) -> int:
    return left.join(right.select(keys), keys=keys, join_type="left anti").num_rows


def compute_diff(parent: Mapping[str, pa.Table], child: Mapping[str, pa.Table]) -> DiffFromParent:
    """Count image and point changes from ``parent`` to ``child`` with pyarrow joins.

    Tables are keyed by file name; ``points.parquet`` absent on a side counts as empty.
    """
    cols = ["image_id", "key", "etag", "size"]
    p_img = parent[IMAGES_TABLE].select(cols)
    c_img = child[IMAGES_TABLE].select(cols)
    common = p_img.join(c_img.select(["image_id"]), keys="image_id", join_type="inner").num_rows
    unchanged = p_img.join(c_img, keys=cols, join_type="inner").num_rows
    point_keys = ["image_id", "row", "col", "label_id", "annotator"]
    p_pts = parent.get(POINTS_TABLE, POINTS_SCHEMA.empty_table())
    c_pts = child.get(POINTS_TABLE, POINTS_SCHEMA.empty_table())
    return DiffFromParent(
        images_added=_anti_count(c_img, p_img, ["image_id"]),
        images_removed=_anti_count(p_img, c_img, ["image_id"]),
        images_changed=common - unchanged,
        points_added=_anti_count(c_pts, p_pts, point_keys),
        points_removed=_anti_count(p_pts, c_pts, point_keys),
    )


def _find_manifest(dirs: Sequence[Path], bucket: str, prefix: str) -> tuple[Path, bytes]:
    for directory in dirs:
        path = cache_path(directory, bucket, prefix + MANIFEST_NAME)
        if path.is_file():
            return path.parent, path.read_bytes()
    searched = ", ".join(str(d) for d in dirs)
    raise ManifestNotFound(f"{prefix}{MANIFEST_NAME} is in none of: {searched}")


def read_version_tables(
    dirs: Sequence[Path],
    bucket: str,
    name: str,
    version: str,
    sha256: str,
    tables: Sequence[str],
) -> tuple[Manifest, dict[str, bytes]]:
    """Read a dataset version's manifest and ``tables`` from the first of ``dirs`` that holds them.

    ``dirs`` are stage or cache roots laid out as ``<dir>/<bucket>/<key>``. The manifest is checked
    against ``sha256`` and each table against the manifest. A table the manifest does not
    list is left out of the result.

    Raises:
        ManifestNotFound: No directory holds the manifest.
        PinMismatch: The manifest's sha256 differs from ``sha256``.
        ChecksumMismatch: A listed table is missing or its size or sha256 differs from its
            manifest entry.
    """
    prefix = dataset_prefix(name, version)
    version_dir, manifest_bytes = _find_manifest(dirs, bucket, prefix)
    if manifest_sha256(manifest_bytes) != sha256:
        raise PinMismatch(f"manifest {prefix}{MANIFEST_NAME} does not match its pin")
    manifest = Manifest.model_validate_json(manifest_bytes)
    blobs: dict[str, bytes] = {}
    for table in tables:
        entry = manifest.files.get(table)
        if entry is None:
            continue
        path = version_dir / table
        blobs[table] = check_file_entry(
            entry, path.read_bytes() if path.is_file() else None, f"{prefix}{table}"
        )
    return manifest, blobs


def read_parent_tables(
    parent_dirs: Sequence[Path], bucket: str, parent: ParentRef
) -> dict[str, bytes]:
    """Read the parent's images and points tables from the first of ``parent_dirs`` that holds them.

    Returns the table bytes by file name; ``points.parquet`` is absent when the parent lacks it.

    Raises:
        ManifestNotFound: No directory holds the parent's manifest.
        PinMismatch: The parent manifest's sha256 differs from ``parent.manifest_sha256``.
        ChecksumMismatch: A table is missing or its size or sha256 differs from its manifest entry.
    """
    _, blobs = read_version_tables(
        parent_dirs,
        bucket,
        parent.dataset,
        parent.version,
        parent.manifest_sha256,
        (IMAGES_TABLE, POINTS_TABLE),
    )
    return blobs


def _parent_tables(
    parent_dirs: Sequence[Path], bucket: str, parent: ParentRef
) -> dict[str, pa.Table]:
    return {
        name: pq.read_table(io.BytesIO(data))
        for name, data in read_parent_tables(parent_dirs, bucket, parent).items()
    }


def stage_dataset(
    stage_dir: Path,
    *,
    parent_dirs: Sequence[Path],
    bucket: str,
    dataset: str,
    version: str,
    kind: Literal["points", "dense"],
    tables: DatasetTables,
    image_store: ImageStore,
    etl_package: str,
    etl_command: str,
    source: SourceInfo,
    parents: Sequence[ParentRef] = (),
    label_mapping: LabelMapping | None = None,
    dropped: Mapping[str, int] | None = None,
    taxonomy: Pin | None = None,
    pool: str | None = None,
    ingests: Sequence[IngestRef] = (),
    labels_ingest: RegistryRef | None = None,
    selection: Selection | None = None,
    repo: Publishable,
) -> tuple[Manifest, str]:
    """Stage a dataset version under ``<stage_dir>/<bucket>/datasets/<dataset>/<version>/``.

    Returns the manifest and its sha256. The tables are written before the manifest. The first
    parent is read from the first of ``parent_dirs`` that holds it. A rerun after a partial stage
    adopts tables whose bytes are identical. Given any of ``pool``, ``ingests``, ``labels_ingest``
    or ``selection``, the manifest is schema version 3 and needs all four.

    Raises:
        ValueError: ``parents`` is given with a pool field.
        pydantic.ValidationError: Some pool fields are given but not all four.
        SchemaValidationError: A table fails its schema or the cross-table rules.
        PublishRefused: The version is already staged, or ``repo`` is dirty or unpushed.
        ManifestNotFound: No directory in ``parent_dirs`` holds the first parent's manifest.
        PinMismatch: The first parent's manifest differs from its ``ParentRef``.
        ChecksumMismatch: A parent table differs from the parent manifest.
        ObjectExists: A staged table already exists with different bytes; the manifest is then
            not written.
    """
    pooled = pool is not None or bool(ingests) or labels_ingest is not None or selection is not None
    if pooled and parents:
        raise ValueError("a version resolved from the pool (schema_version 3) cannot have parents")
    conformed = _conform_all(tables.by_file_name(), DATASET_TABLES)
    validate_dataset_tables(kind, conformed)
    blobs = {name: table_bytes(table) for name, table in conformed.items()}
    version_dir = cache_path(stage_dir, bucket, dataset_prefix(dataset, version))
    refuse_if_staged(version_dir)
    diff = None
    if parents:
        diff = compute_diff(_parent_tables(parent_dirs, bucket, parents[0]), conformed)
    manifest = Manifest(
        schema_version=3 if pooled else 1,
        dataset=dataset,
        version=version,
        kind=kind,
        created_at=datetime.now(UTC),
        image_store=image_store,
        etl=_etl_info(etl_package, etl_command, repo),
        source=source,
        parents=tuple(parents),
        label_mapping=label_mapping,
        files=_file_entries(conformed, blobs),
        stats=_dataset_stats(conformed, dropped or {}),
        diff_from_parent=diff,
        taxonomy=taxonomy,
        pool=pool,
        ingests=tuple(ingests),
        labels_ingest=labels_ingest,
        selection=selection,
    )
    manifest_bytes = dump_manifest(manifest)
    _write_version(version_dir, blobs, manifest_bytes)
    return manifest, manifest_sha256(manifest_bytes)


def stage_taxonomy(
    stage_dir: Path,
    *,
    bucket: str,
    name: str,
    version: str,
    tables: TaxonomyTables,
    etl_package: str,
    etl_command: str,
    source: SourceInfo,
    repo: Publishable,
) -> tuple[TaxonomyManifest, str]:
    """Stage a taxonomy version under ``<stage_dir>/<bucket>/taxonomy/<name>/<version>/``.

    Returns the manifest and its sha256.

    Raises:
        SchemaValidationError: A table fails its schema, ids repeat in a
            table, a ``parent_id`` is not a benthic attribute id, or the parent graph holds a cycle.
        PublishRefused: The version is already staged, or ``repo`` is dirty or unpushed.
        ObjectExists: A staged table already exists with different bytes; the manifest is then
            not written.
    """
    conformed = _conform_all(tables.by_file_name(), TAXONOMY_TABLES)
    validate_taxonomy_tables(conformed)
    blobs = {table_name: table_bytes(table) for table_name, table in conformed.items()}
    version_dir = cache_path(stage_dir, bucket, taxonomy_prefix(name, version))
    refuse_if_staged(version_dir)
    manifest = TaxonomyManifest(
        schema_version=1,
        name=name,
        version=version,
        created_at=datetime.now(UTC),
        etl=_etl_info(etl_package, etl_command, repo),
        source=source,
        files=_file_entries(conformed, blobs),
    )
    manifest_bytes = dump_manifest(manifest)
    _write_version(version_dir, blobs, manifest_bytes)
    return manifest, manifest_sha256(manifest_bytes)


def stage_feature_set(
    stage_dir: Path,
    *,
    dataset_dirs: Sequence[Path],
    bucket: str,
    dataset: Pin,
    family: str,
    index: pa.Table,
    extractor: Mapping[str, Any],
    allow_missing: bool = False,
    etl_package: str,
    etl_command: str,
    repo: Publishable,
) -> FeatureSetPin:
    """Stage a feature set under ``<stage_dir>/<bucket>/datasets/<d>/<v>/features/<family>/``.

    The dataset version is read from the first of ``dataset_dirs`` that holds its manifest: the
    stage directory for a version staged alongside, or the cache that ``sync_tables`` filled for a
    published one. ``index.parquet`` is written before ``manifest.json``. The set manifest pins
    ``dataset`` and records ``extractor``, from which promote writes the family's
    ``_extractor_spec.json``.

    Returns:
        The feature-set pin of the staged manifest, which promote publishes unchanged.

    Raises:
        ValueError: ``extractor`` lacks an identity key, ``family`` is not a key segment, or the
            dataset's image store is not ``images/<segment>/`` in ``bucket``.
        PublishRefused: The set's manifest is already staged, or ``repo`` is dirty or unpushed.
        ManifestNotFound: No directory in ``dataset_dirs`` holds the dataset manifest.
        PinMismatch: The dataset manifest differs from ``dataset``.
        ChecksumMismatch: The dataset's ``images.parquet`` differs from its manifest.
        SchemaValidationError: ``index`` does not conform to ``FEATURE_INDEX_SCHEMA``.
        FeatureIndexInvalid: ``index`` names an image outside the version, repeats an image or a
            key, gives a key other than that image's file under ``features/<store>/<family>/``, or
            leaves images out without ``allow_missing``.
        ObjectExists: A staged file already exists with different bytes.
    """
    extractor_identity(extractor)
    set_dir = cache_path(
        stage_dir, bucket, feature_set_prefix(dataset.name, dataset.version, family)
    )
    manifest, blobs = read_version_tables(
        dataset_dirs,
        bucket,
        dataset.name,
        dataset.version,
        dataset.manifest_sha256,
        (IMAGES_TABLE,),
    )
    images = pq.read_table(io.BytesIO(blobs[IMAGES_TABLE]), columns=["image_id"])
    conformed = conform(index, FEATURE_INDEX_SCHEMA)
    store = feature_store_name(manifest.image_store, bucket)
    missing = check_index(
        conformed, set(images.column("image_id").to_pylist()), allow_missing, store, family
    )
    refuse_if_staged(set_dir)
    index_bytes = table_bytes(conformed)
    set_manifest = FeatureSetManifest(
        schema_version=1,
        dataset=dataset,
        family=family,
        extractor=dict(extractor),
        files={
            FEATURE_INDEX_NAME: FileEntry(
                sha256=hashlib.sha256(index_bytes).hexdigest(),
                bytes=len(index_bytes),
                rows=conformed.num_rows,
            )
        },
        stats=FeatureSetStats(n_images=conformed.num_rows, n_missing=missing),
        etl=_etl_info(etl_package, etl_command, repo),
        created_at=datetime.now(UTC),
    )
    manifest_bytes = dump_manifest(set_manifest)
    _write_version(set_dir, {FEATURE_INDEX_NAME: index_bytes}, manifest_bytes)
    return FeatureSetPin(
        dataset=dataset, family=family, manifest_sha256=manifest_sha256(manifest_bytes)
    )


def _part_stats(tables: Mapping[str, pa.Table], dropped: Mapping[str, int]) -> PartStats:
    points = tables.get(POINTS_TABLE)
    return PartStats(
        n_images=tables[IMAGES_TABLE].num_rows,
        n_points=points.num_rows if points is not None else 0,
        image_bytes=pc.sum(tables[IMAGES_TABLE].column("size")).as_py() or 0,
        dropped=dict(dropped),
    )


def _check_part_tables(
    kind: Literal["points", "dense"], group: str, tables: Mapping[str, pa.Table]
) -> None:
    """Refuse a part whose tables disagree with its kind, its group or each other."""
    expected = (
        {IMAGES_TABLE, POINTS_TABLE} if kind == "points" else {IMAGES_TABLE, LABEL_COUNTS_TABLE}
    )
    if set(tables) != expected:
        raise SchemaValidationError(
            f"a {kind} part needs tables {sorted(expected)}, not {sorted(tables)}"
        )
    images = tables[IMAGES_TABLE]
    groups = set(images.column("group").to_pylist()) - {group}
    if groups:
        raise SchemaValidationError(
            f"part of group {group!r} holds rows with group values {sorted(groups)}"
        )
    counts = pc.value_counts(images.column("image_id")).to_pylist()
    repeated = sorted(row["values"] for row in counts if row["counts"] > 1)
    if repeated:
        raise SchemaValidationError(f"part image_ids {repeated[:10]} repeat")
    owned_name, owned_label = (
        (POINTS_TABLE, "points") if kind == "points" else (LABEL_COUNTS_TABLE, "label_counts")
    )
    orphans = set(tables[owned_name].column("image_id").to_pylist()) - set(
        images.column("image_id").to_pylist()
    )
    if orphans:
        raise SchemaValidationError(
            f"{owned_label} image_ids {sorted(orphans)[:10]} are not images of the part"
        )


def stage_part(
    stage_dir: Path,
    *,
    bucket: str,
    family: str,
    group: str,
    kind: Literal["points", "dense"],
    part_tables: Mapping[str, pa.Table],
    image_store: ImageStore,
    source: SourceInfo,
    etl_package: str,
    etl_command: str,
    dropped: Mapping[str, int] | None = None,
    created_at: datetime,
    repo: Publishable,
) -> tuple[IngestPart, IngestRef]:
    """Stage one group's part under ``<stage_dir>/<bucket>/pool/<family>/<group>/<ingest_id>/``.

    ``part_tables`` holds ``images.parquet`` and, for a points part, ``points.parquet``, for a
    dense part, ``stats/label_counts.parquet``. The
    ingest_id is the ``created_at`` date and the content sha7. A new part folder appears whole,
    tables and ``ingest.json`` together; in a part folder already staged, a table with identical
    bytes is adopted.

    Returns:
        The part's ``ingest.json`` model and the ref that pins it.

    Raises:
        ValueError: ``family`` is not a lowercase key segment, or ``group`` not a group segment.
        SchemaValidationError: A table fails its schema, the table set does not match ``kind``, a
            row's ``group`` is not ``group``, an ``image_id`` repeats, or a point or label count
            names an image outside the part.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes; ``ingest.json`` is then
            not written.
    """
    conformed = _conform_all(part_tables, DATASET_TABLES)
    _check_part_tables(kind, group, conformed)
    blobs = {name: table_bytes(table) for name, table in conformed.items()}
    files = _file_entries(conformed, blobs)
    content = content_sha256(files, dropped or {})
    part = IngestPart(
        schema_version=1,
        family=family,
        group=group,
        ingest_id=ingest_id(created_at, content),
        kind=kind,
        image_store=image_store,
        source=source,
        etl=_etl_info(etl_package, etl_command, repo),
        files=files,
        stats=_part_stats(conformed, dropped or {}),
        created_at=created_at,
        content_sha256=content,
    )
    part_dir = cache_path(stage_dir, bucket, pool_part_prefix(family, group, part.ingest_id))
    ingest_bytes = dump_manifest(part)
    _write_ingest(stage_dir, part_dir, blobs, ingest_bytes)
    ref = IngestRef(group=group, ingest_id=part.ingest_id, sha256=manifest_sha256(ingest_bytes))
    return part, ref


def stage_registry(
    stage_dir: Path,
    *,
    bucket: str,
    family: str,
    labels: pa.Table,
    source: SourceInfo,
    etl_package: str,
    etl_command: str,
    label_mapping: LabelMapping | None = None,
    seed: SeedInfo | None = None,
    taxonomy: Pin | None = None,
    parts: Mapping[str, str] | None = None,
    dropped: Mapping[str, int] | None = None,
    created_at: datetime,
    repo: Publishable,
) -> tuple[LabelRegistry, str]:
    """Stage a family's label registry.

    The registry goes under ``<stage_dir>/<bucket>/pool/<family>/_labels/<ingest_id>/``. The
    ingest_id is the ``created_at`` date and the sha7 of the content: ``labels.parquet``, the
    label mapping, the seed, the taxonomy pin, ``parts`` and ``dropped``. ``parts`` maps each group
    to the ingest_id staged with the registry and ``dropped`` counts drops that belong to no part.
    A new registry folder appears whole, ``labels.parquet`` and ``ingest.json`` together; in a
    registry folder already staged, a ``labels.parquet`` with identical bytes is adopted.

    Returns:
        The registry's ``ingest.json`` model and the sha256 of its bytes.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
        SchemaValidationError: ``labels`` fails its schema or the label table rules: a
            repeated ``label_id``, an id below 1, or names that repeat when case-folded.
        PublishRefused: ``repo`` is dirty or unpushed.
        ObjectExists: A staged file already exists with different bytes; ``ingest.json`` is then
            not written.
    """
    conformed = {LABELS_TABLE: conform(labels, LABELS_SCHEMA)}
    _check_labels(conformed[LABELS_TABLE])
    blobs = {LABELS_TABLE: table_bytes(conformed[LABELS_TABLE])}
    files = _file_entries(conformed, blobs)
    content = registry_content_sha256(files, label_mapping, seed, taxonomy, parts, dropped)
    registry = LabelRegistry(
        schema_version=1,
        family=family,
        ingest_id=ingest_id(created_at, content),
        files=files,
        source=source,
        etl=_etl_info(etl_package, etl_command, repo),
        created_at=created_at,
        content_sha256=content,
        label_mapping=label_mapping,
        seed=seed,
        taxonomy=taxonomy,
        parts=None if parts is None else dict(parts),
        dropped=None if dropped is None else dict(dropped),
    )
    registry_dir = cache_path(stage_dir, bucket, pool_labels_prefix(family, registry.ingest_id))
    ingest_bytes = dump_manifest(registry)
    _write_ingest(stage_dir, registry_dir, blobs, ingest_bytes)
    return registry, manifest_sha256(ingest_bytes)
