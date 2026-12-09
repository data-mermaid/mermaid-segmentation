"""Thin IO nodes: reads and writes whose targets come from an earlier node's output, so no dataset can hold them.

Each takes the ``S3ClientDataset`` client or a run's settings and a request built by a pure node,
and returns the facts it read or the files it wrote. Every decision about those facts is made by a
pure node.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
from botocore.exceptions import ClientError

from coralnet_scraper.s3_io import pooled_image_ids
from segdata_etl.catalog_datasets import (
    CoralNetBuildRun,
    CoralNetIngestRun,
    PoolFamilyState,
    RawIngestRun,
    ScrapeLocation,
)
from segdata_etl.common.copy_plan import ImageOutcome
from segdata_etl.common.featurevector import GatheredFeatures, gather_features
from segdata_etl.common.ingested import IngestedDataset
from segdata_etl.common.labels import load_taxonomy
from segdata_etl.common.release import S3Target, UploadBatch, preflight, upload_batches
from segdata_etl.common.s3_objects import SourceChanged
from segdata_etl.datasets import mermaid
from segdata_etl.datasets.coralnet import ingest as coralnet_ingest
from segdata_etl.datasets.coralnet.annotations import (
    AnnotationsBuild,
    build_annotations,
    list_source_folders,
)
from segdata_etl.datasets.coralnet.images import build_images
from segdata_etl.datasets.coralnet.io import write_parquet_deterministic
from segdata_etl.datasets.coralnet.markers import MarkerInfo, read_markers, skipped_of
from segdata_etl.datasets.coralnet.schemas import (
    ANNOTATIONS_PRIMARY_KEY,
    ANNOTATIONS_SCHEMA,
    IMAGES_PRIMARY_KEY,
    IMAGES_SCHEMA,
)
from segdata_etl.datasets.external import IngestedImage, probe_one
from segdata_etl.pool.build import PoolPart, pinned_taxonomy_ids, read_pool_parts
from segdata_etl.pool.index import head_stored
from segdata_etl.pool.selection import SelectionConfig, resolve_labels_ingest, resolve_refs
from segdata_etl.pool.stage import FamilySnapshot, family_snapshot, published_ingests
from segdata_spec import DATASET_BUCKET
from segdata_spec.features import extractor_key
from segdata_spec.git import Publishable
from segdata_spec.layout import (
    INGEST_NAME,
    LABELS_DIR,
    MANIFEST_NAME,
    cache_path,
    feature_set_prefix,
    pool_prefix,
)
from segdata_spec.manifest import ImageStore, IngestRef, Pin, Selection
from segdata_spec.pool import IngestPart, LabelRegistry
from segdata_spec.read import Taxonomy, VersionTables
from segdata_spec.s3 import exists, get_bytes, is_not_found, is_precondition_failed

logger = logging.getLogger(__name__)


def probe_ingested_images(
    client: Any, ingested: IngestedDataset, images: Sequence[IngestedImage], workers: int
) -> list[ImageOutcome]:
    """HEAD and sniff each ingested image on ``workers`` threads, in ``images`` order.

    Raises:
        SourceChanged: An image changed since the listing or while it was read.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda image: probe_one(client, ingested, image), images))


def head_image_store(
    client: Any, image_prefix: str, keys: Sequence[str]
) -> dict[str, tuple[int, str] | None]:
    """HEAD each key under ``image_prefix``: its size and CRC64NVME, or None when absent."""
    return head_stored(client, image_prefix, keys)


def _read_mask(client: Any, ingested: IngestedDataset, image: IngestedImage) -> bytes:
    """GET ``image``'s ingested mask, if it still has its listed ETag.

    Raises:
        SourceChanged: The mask's ETag differs from the listing.
    """
    key = ingested.prefix + str(image.mask_key)
    etag = ingested.objects[str(image.mask_key)].etag
    try:
        data: bytes = client.get_object(Bucket=ingested.bucket, Key=key, IfMatch=f'"{etag}"')[
            "Body"
        ].read()
    except ClientError as exc:
        if is_precondition_failed(exc):
            raise SourceChanged(
                f"s3://{ingested.bucket}/{key} changed since it was listed"
            ) from exc
        raise
    return data


def read_masks(
    client: Any, ingested: IngestedDataset, images: Sequence[IngestedImage], workers: int
) -> dict[str, bytes]:
    """Download each image's ingested mask on ``workers`` threads, keyed by image id.

    Raises:
        SourceChanged: A mask's ETag differs from the listing.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        masks = list(pool.map(lambda image: _read_mask(client, ingested, image), images))
    return {image.image_id: mask for image, mask in zip(images, masks, strict=True)}


def probe_mermaid_images(
    client: Any,
    regions: Mapping[str, tuple[Any, Any]],
    pool_rows: Mapping[str, dict[str, Any]],
    workers: int,
) -> list[ImageOutcome]:
    """Probe each MERMAID source image on ``workers`` threads, in image id order.

    Raises:
        SourceChanged: A source image was replaced between its HEAD and its read.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(
            pool.map(
                lambda image_id: mermaid.probe_image(
                    client, image_id, regions[image_id], pool_rows
                ),
                sorted(regions),
            )
        )


@dataclass(frozen=True)
class RegistryTaxonomy:
    """The taxonomy the newest registry pins, or None when there is no registry or no pin.

    A Kedro dataset refuses to hold None, so the absent taxonomy travels in this wrapper.
    """

    taxonomy: Taxonomy | None


def registry_taxonomy(
    checked_repo: Publishable, client: Any, pool_state: PoolFamilyState, cache_dir: str
) -> RegistryTaxonomy:
    """Read the taxonomy the family's newest registry pins, synced into ``cache_dir``.

    ``checked_repo`` is only a dependency: the pool is read after the repo and taxonomy checks.

    Raises:
        PublishRefused: The registry's pinned taxonomy is not published.
    """
    registry = pool_state.snapshot.registry
    if registry is None or registry[0].taxonomy is None:
        return RegistryTaxonomy(None)
    return RegistryTaxonomy(
        load_taxonomy(client, DATASET_BUCKET, registry[0].taxonomy, cache_dir=Path(cache_dir))
    )


def resolve_parts(
    checked_repo: Publishable,
    selection_record: Selection,
    client: Any,
    cfg: SelectionConfig,
    excluded: set[str],
) -> list[IngestRef]:
    """Resolve the refs of the published parts ``cfg`` selects, less the ``excluded`` groups.

    ``checked_repo`` and ``selection_record`` are only dependencies: the pool is read after the
    repo and selection checks, the label-mapping snapshot's sha256 included.

    Raises:
        ManifestNotFound: A pinned ingest is not published.
        ValueError: A pinned group is excluded.
    """
    return resolve_refs(cfg, client, excluded)


def resolve_registry(
    checked_repo: Publishable, selection_record: Selection, client: Any, cfg: SelectionConfig
) -> tuple[str, str]:
    """Resolve the ingest_id and ``ingest.json`` sha256 of the label registry ``cfg`` selects.

    ``checked_repo`` and ``selection_record`` are only dependencies: the pool is read after the
    repo and selection checks, the label-mapping snapshot's sha256 included.

    Raises:
        ManifestNotFound: The named registry is not published, or the family has none.
    """
    return resolve_labels_ingest(cfg, client)


def read_pool(
    checked_repo: Publishable,
    client: Any,
    stage_dir: str | None,
    cache_dir: str,
    cfg: SelectionConfig,
    refs: Sequence[IngestRef],
    labels_ref: tuple[str, str],
) -> tuple[list[PoolPart], tuple[LabelRegistry, pa.Table]]:
    """Fetch and read the parts and the registry, reading ``stage_dir`` first, then ``cache_dir``.

    ``checked_repo`` is only a dependency: the pool is read after the repo and selection checks.

    Raises:
        ValueError: ``stage_dir`` is None, as its runtime param is not given.
        PinMismatch: A part's or the registry's ``ingest.json`` differs from its ref.
        ChecksumMismatch: A part or registry file differs from its ``ingest.json`` entry.
    """
    if stage_dir is None:
        raise ValueError(
            "read_pool needs `stage_dir`; set its runtime param with kedro run --params "
            "(see conf/base/parameters.yml)"
        )
    return read_pool_parts(client, Path(stage_dir), Path(cache_dir), cfg.family, refs, labels_ref)


@dataclass(frozen=True)
class TaxonomyIds:
    """The pinned taxonomy's benthic attribute and growth form ids, or None for identity labels.

    A Kedro dataset refuses to hold None, so the absent ids travel in this wrapper.
    """

    ids: tuple[set[str], set[str]] | None


def taxonomy_ids(
    checked_repo: Publishable, client: Any, cache_dir: str, cfg: SelectionConfig
) -> TaxonomyIds:
    """Sync a mapped selection's pinned taxonomy into ``cache_dir`` and read its ids.

    ``checked_repo`` is only a dependency: the taxonomy is read after the repo and selection checks.

    Raises:
        PublishRefused: The taxonomy pin is not published.
    """
    if cfg.label_mode == "identity":
        return TaxonomyIds(None)
    assert cfg.taxonomy is not None
    return TaxonomyIds(pinned_taxonomy_ids(client, Path(cache_dir), cfg.taxonomy))


def _stage_path(node: str, stage_dir: str | None) -> Path:
    """Return ``stage_dir`` as a path, refusing the null its runtime param resolves to.

    Raises:
        ValueError: ``stage_dir`` is None, as its runtime param is not given.
    """
    if stage_dir is None:
        raise ValueError(
            f"{node} needs `stage_dir`; set its runtime param with kedro run --params "
            "(see conf/base/parameters.yml)"
        )
    return Path(stage_dir)


def seed_snapshot(
    checked_repo: Publishable, client: Any, stage_dir: str | None, cache_dir: str, family: str
) -> FamilySnapshot:
    """Snapshot ``family``'s staged and published parts and registries, reading ``stage_dir`` first.

    ``checked_repo`` is only a dependency: the pool is read after the repo and version checks.

    Raises:
        ValueError: ``stage_dir`` is None, as its runtime param is not given.
    """
    return family_snapshot(client, _stage_path("seed_snapshot", stage_dir), Path(cache_dir), family)


def ingested_parts(
    checked_repo: Publishable, client: Any, stage_dir: str | None, family: str
) -> list[IngestPart]:
    """Return every staged part of ``family``, then every published one.

    ``checked_repo`` is only a dependency: the pool is read after the repo and version checks.

    Raises:
        ValueError: ``stage_dir`` is None, as its runtime param is not given.
    """
    root = cache_path(_stage_path("ingested_parts", stage_dir), DATASET_BUCKET, pool_prefix(family))
    staged = [
        IngestPart.model_validate_json(path.read_bytes())
        for path in sorted(root.glob(f"*/*/{INGEST_NAME}"))
        if path.parent.parent.name != LABELS_DIR
    ]
    published, _ = published_ingests(client, DATASET_BUCKET, family)
    return [*staged, *(part for part, _ in published)]


def feature_set_state(
    checked_repo: Publishable, client: Any, stage_dir: str | None, pin: Pin, family: str
) -> tuple[bool, bool]:
    """Return whether feature set ``family`` of ``pin`` is published, and whether it is staged.

    ``checked_repo`` is only a dependency: the set is looked up after the repo and version checks.

    Raises:
        ValueError: ``stage_dir`` is None, as its runtime param is not given.
    """
    prefix = feature_set_prefix(pin.name, pin.version, family)
    staged_manifest = (
        cache_path(_stage_path("feature_set_state", stage_dir), DATASET_BUCKET, prefix)
        / MANIFEST_NAME
    )
    return exists(client, DATASET_BUCKET, prefix + MANIFEST_NAME), staged_manifest.exists()


@dataclass(frozen=True)
class StoredExtractor:
    """The bytes of a family's stored extractor spec, or None when the family has none.

    A Kedro dataset refuses to hold None, so the absent spec travels in this wrapper.
    """

    spec: bytes | None


def stored_extractor(
    checked_repo: Publishable, client: Any, image_store: ImageStore, family: str
) -> StoredExtractor:
    """Read ``family``'s stored extractor spec for ``image_store``.

    ``checked_repo`` is only a dependency: the spec is read after the repo and version checks.

    Raises:
        ValueError: The image store is not a valid store, or ``family`` is not a lowercase key
            segment; raised before any S3 call.
    """
    key = extractor_key(image_store, DATASET_BUCKET, family)
    try:
        return StoredExtractor(get_bytes(client, DATASET_BUCKET, key))
    except ClientError as exc:
        if is_not_found(exc):
            return StoredExtractor(None)
        raise


def gather(
    checked_repo: Publishable,
    client: Any,
    tables: VersionTables,
    template: str | None,
    family: str,
    extractor: dict[str, Any],
    workers: int,
    allow_missing: bool,
) -> GatheredFeatures:
    """Gather each image's vector for feature set ``family`` with ``gather_features``.

    ``checked_repo`` is only a dependency: no vector is read before the repo and version checks.

    Raises:
        ValueError: The image store or ``family`` is not a valid feature store, or the template
            does not resolve for a row that adopts no file.
        FeatureVectorsMissing: Images have neither a family file nor a present template source,
            and ``allow_missing`` is false.
        FeatureVectorsInvalid: A vector is refused.
        SourceChanged: A source no longer matches its HEAD ETag.
    """
    # check_inputs refuses a version without points.
    assert tables.points is not None
    return gather_features(
        client,
        tables.images,
        tables.points,
        template,
        image_store=tables.manifest.image_store,
        family=family,
        feature_dim=extractor["feature_dim"],
        workers=workers,
        allow_missing=allow_missing,
    )


def coralnet_source_ids(client: Any, scrape: ScrapeLocation, run: CoralNetBuildRun) -> list[int]:
    """Return the run's requested source ids, else every ``s<id>/`` folder under the scrape prefix."""
    if run.source_ids is not None:
        return list(run.source_ids)
    return list_source_folders(client, scrape.bucket, scrape.prefix)


def build_coralnet_annotations(
    scrape: ScrapeLocation, run: CoralNetBuildRun, source_ids: list[int]
) -> AnnotationsBuild:
    """Merge the CSVs of ``source_ids`` with ``build_annotations``.

    Raises:
        ValueError: Two included sources give one Label ID different names.
    """
    return build_annotations(source_ids, scrape.bucket, scrape.prefix, workers=run.workers)


def write_coralnet_annotations(run: CoralNetBuildRun, build: AnnotationsBuild) -> list[str]:
    """Write the annotations parquet and the id2name JSON under the run's ``out_dir``; return their paths."""
    out_path = run.path("annotations")
    write_parquet_deterministic(
        build.annotations, out_path, ANNOTATIONS_SCHEMA, ANNOTATIONS_PRIMARY_KEY
    )
    logger.info("Wrote annotations parquet: %s (%d rows)", out_path, len(build.annotations))
    json_path = run.path("id2name", suffix="json")
    json_path.write_text(json.dumps(build.id2name, sort_keys=True, indent=2) + "\n")
    logger.info("Wrote id2name: %s (%d labels)", json_path, len(build.id2name))
    return [str(out_path), str(json_path)]


def build_coralnet_images(
    scrape: ScrapeLocation, run: CoralNetBuildRun, annotations: pd.DataFrame
) -> pd.DataFrame:
    """Scan the JPEG header of each annotated image with ``build_images``."""
    return build_images(annotations, scrape.bucket, scrape.prefix, workers=run.workers)


def write_coralnet_images(run: CoralNetBuildRun, images: pd.DataFrame) -> list[str]:
    """Write the images parquet under the run's ``out_dir``; return its path."""
    out_path = run.path("images")
    write_parquet_deterministic(images, out_path, IMAGES_SCHEMA, IMAGES_PRIMARY_KEY)
    logger.info("Wrote images parquet: %s (%d rows)", out_path, len(images))
    return [str(out_path)]


def read_image_accounting(
    client: Any,
    scrape: ScrapeLocation,
    run: CoralNetBuildRun,
    marker_sources: list[int],
    missing_sources: list[int],
) -> tuple[dict[int, frozenset[str]], dict[int, frozenset[int]]]:
    """Read the skipped image ids of ``marker_sources`` and the pooled image ids of ``missing_sources``.

    Raises:
        RuntimeError: A source's completion marker is unreadable or malformed.
    """
    markers = read_markers(
        client, scrape.bucket, scrape.prefix, marker_sources, workers=run.workers
    )
    pooled = {sid: pooled_image_ids(client, sid) for sid in missing_sources}
    return skipped_of(markers), pooled


def existing_keys(client: Any, scrape: ScrapeLocation, plan: Mapping[str, str]) -> list[str]:
    """Return the keys among the upload ``plan``'s (local path to key) that exist in the bucket."""
    return [key for key in plan.values() if exists(client, scrape.bucket, key)]


def upload_files(client: Any, scrape: ScrapeLocation, plan: dict[str, str]) -> dict[str, str]:
    """Upload each local path of ``plan`` to its key in the scrape bucket; return ``plan``."""
    for local_path, key in plan.items():
        logger.info("Uploading %s -> s3://%s/%s", local_path, scrape.bucket, key)
        client.upload_file(local_path, scrape.bucket, key)
    return plan


def read_build(
    client: Any, scrape: ScrapeLocation, run: CoralNetIngestRun
) -> coralnet_ingest.BuildTables:
    """Read the build run's tables from the scrape bucket, kept to the run's source ids when given."""
    return coralnet_ingest.read_build(client, scrape.bucket, run.build_run, run.source_ids)


def read_coralnet_markers(
    client: Any, scrape: ScrapeLocation, source_ids: list[int], run: CoralNetIngestRun
) -> dict[int, MarkerInfo]:
    """Read the completion marker of each of ``source_ids`` that has one.

    Raises:
        RuntimeError: A source's completion marker is unreadable or malformed.
    """
    return read_markers(client, scrape.bucket, scrape.prefix, source_ids, workers=run.workers)


def preflight_raw_release(
    client: Any, target: S3Target, dataset_name: str, run: RawIngestRun
) -> RawIngestRun:
    """Refuse a release whose files exist, unless ``run.overwrite``; return ``run``.

    Raises:
        FileExistsError: A release file exists and ``run.overwrite`` is false.
    """
    preflight(client, target, dataset_name, overwrite=run.overwrite)
    return run


def upload_raw_files(
    client: Any, target: S3Target, batches: list[UploadBatch], run: RawIngestRun
) -> dict[str, int]:
    """Upload each batch to the target bucket; return how many files each group sent."""
    return upload_batches(client, target, batches, workers=run.workers)
