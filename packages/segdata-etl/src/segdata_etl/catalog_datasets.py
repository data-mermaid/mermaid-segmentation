"""Kedro datasets: the reads and writes of the Kedro pipelines, each wrapping an existing helper.

Every dataset builds its S3 client with ``make_s3_client`` at load or save time, so a test swaps
in a fake by patching this module's ``make_s3_client``. Kedro wraps any error raised here in a
``DatasetError`` whose ``__cause__`` is the original exception.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
from kedro.io import AbstractDataset, DatasetError

from segdata_etl.common.ingested import IngestedDataset, read_ingested
from segdata_etl.common.labels import load_taxonomy
from segdata_etl.common.release import INGEST_BUCKET
from segdata_etl.common.s3_objects import make_s3_client
from segdata_etl.label_maps.curated import CuratedSource, curated_source, load_curated
from segdata_etl.pool.index import PoolIndex, group_index, stored_ids
from segdata_etl.pool.ingest import GroupTables, StagedIngest, stage_ingest
from segdata_etl.pool.stage import held_groups
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import Publishable, publishable_repo
from segdata_spec.layout import image_prefix
from segdata_spec.manifest import ImageStore, LabelMapping, Pin, SourceInfo
from segdata_spec.read import Taxonomy
from segdata_spec.taxonomy import taxonomy_pin


class _LoadOnly(AbstractDataset[None, Any]):
    """A dataset a pipeline only reads."""

    def save(self, data: None) -> None:
        raise DatasetError(f"{type(self).__name__} is read-only")

    def _describe(self) -> dict[str, Any]:
        return {}


class PublishableRepoDataset(_LoadOnly):
    """The repo this package is in, refused unless its git tree is clean and pushed."""

    def load(self) -> Publishable:
        """Return the repo; raise ``PublishRefused`` when its tree is dirty or unpushed."""
        return publishable_repo(Path(__file__).resolve().parent)


@dataclass(frozen=True)
class PinnedTaxonomy:
    """A synced taxonomy and the pin it was synced by."""

    pin: Pin
    taxonomy: Taxonomy


class PinnedTaxonomyDataset(_LoadOnly):
    """The pinned ``mermaid-benthic`` taxonomy, checked as published and synced into ``cache_dir``."""

    def __init__(
        self, *, taxonomy_version: str, taxonomy_manifest_sha256: str, cache_dir: str
    ) -> None:
        """Pin ``mermaid-benthic`` at ``taxonomy_version``, synced into ``cache_dir``."""
        self._pin = taxonomy_pin(taxonomy_version, taxonomy_manifest_sha256)
        self._cache_dir = Path(cache_dir)

    def load(self) -> PinnedTaxonomy:
        """Refuse an unpublished pin, sync the taxonomy and open it."""
        taxonomy = load_taxonomy(
            make_s3_client(), DATASET_BUCKET, self._pin, cache_dir=self._cache_dir
        )
        return PinnedTaxonomy(self._pin, taxonomy)


class IngestedPrefixDataset(_LoadOnly):
    """The manifest, annotations, classes and object listing ``segdata ingest`` published."""

    def __init__(self, *, dataset: str) -> None:
        """Read ``dataset``'s files."""
        self._dataset = dataset

    def load(self) -> IngestedDataset:
        """Read the ingest prefix of the dataset."""
        return read_ingested(make_s3_client(), self._dataset, bucket=INGEST_BUCKET)


@dataclass(frozen=True)
class CuratedMap:
    """A dataset's curated label map, keyed by class name, and its CSV's provenance."""

    table: pa.Table
    source: CuratedSource


class CuratedLabelMapDataset(_LoadOnly):
    """The curated label map shipped with the package for ``dataset``."""

    def __init__(self, *, dataset: str) -> None:
        """Read ``dataset``'s files."""
        self._dataset = dataset

    def load(self) -> CuratedMap:
        """Read the curated CSV and its provenance."""
        return CuratedMap(load_curated(self._dataset, key="name"), curated_source(self._dataset))


@dataclass(frozen=True)
class PoolFamilyState:
    """What a family's pool and image store hold before an ingest keys its images.

    Attributes:
        stems: The image store's keys, each less its extension and CRC suffix.
        indexes: The index of each group with a staged or published part.
    """

    stems: frozenset[str]
    indexes: dict[str, PoolIndex]


class PoolFamilyStateDataset(_LoadOnly):
    """The pool index of every staged or published group of ``family`` and its image store's stems."""

    def __init__(self, *, family: str, stage_dir: str, cache_dir: str) -> None:
        """Read ``family`` from ``stage_dir`` first, then the bucket, syncing into ``cache_dir``."""
        self._family = family
        self._stage_dir = Path(stage_dir)
        self._cache_dir = Path(cache_dir)

    def load(self) -> PoolFamilyState:
        """List the image store and index every group that has a part."""
        client = make_s3_client()
        groups = held_groups(client, self._stage_dir, DATASET_BUCKET, self._family).values()
        return PoolFamilyState(
            stems=stored_ids(client, image_prefix(self._family)),
            indexes={
                group: group_index(client, self._stage_dir, self._cache_dir, self._family, group)
                for group in sorted(groups)
            },
        )


class S3ClientDataset(_LoadOnly):
    """An S3 client pooled for ``workers`` threads: the one resource the thin IO nodes take."""

    def __init__(self, *, workers: int) -> None:
        """Size the client's connection pool for ``workers`` threads."""
        self._workers = workers

    def load(self) -> Any:
        """Build the client."""
        return make_s3_client(workers=self._workers)


@dataclass(frozen=True)
class StagingRequest:
    """Everything ``stage_ingest`` takes besides the client and the stage and cache dirs."""

    family: str
    kind: Literal["points", "dense"]
    groups: list[GroupTables]
    labels: pa.Table
    label_mapping: LabelMapping | None
    taxonomy: Pin | None
    image_store: ImageStore
    source: SourceInfo
    release_dropped: dict[str, int] | None
    command: str
    repo: Publishable


class StagedIngestDataset(AbstractDataset[StagingRequest, StagedIngest]):
    """A family's label registry and pool parts, staged write-once under ``stage_dir``.

    Saving stages the request; loading returns what that save staged, so a later node can act on
    the emptied groups.
    """

    def __init__(self, *, stage_dir: str, cache_dir: str) -> None:
        """Stage under ``stage_dir``; read earlier parts through ``cache_dir``."""
        self._stage_dir = Path(stage_dir)
        self._cache_dir = Path(cache_dir)
        self._staged: StagedIngest | None = None

    def save(self, data: StagingRequest) -> None:
        """Stage the registry and the parts ``data`` describes."""
        self._staged = stage_ingest(
            make_s3_client(),
            self._stage_dir,
            self._cache_dir,
            **{field.name: getattr(data, field.name) for field in fields(data)},
        )

    def load(self) -> StagedIngest:
        """Return what this run's save staged."""
        if self._staged is None:
            raise DatasetError("nothing was staged in this run")
        return self._staged

    def _describe(self) -> dict[str, Any]:
        return {"stage_dir": str(self._stage_dir)}
