"""Kedro datasets: the reads and writes of the Kedro pipelines, each wrapping an existing helper.

Every dataset builds its S3 client with ``make_s3_client`` at load or save time, so a test swaps
in a fake by patching this module's ``make_s3_client``. Kedro wraps any error raised here in a
``DatasetError`` whose ``__cause__`` is the original exception.

Every runtime param in the catalog resolves to null when ``--params`` omits it, so each dataset
refuses, through ``_required``, a null value it needs.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, TypeVar

import pandas as pd
import pyarrow as pa
import yaml
from kedro.io import AbstractDataset, DatasetError

from segdata_etl.common.copy_plan import stage_bytes
from segdata_etl.common.ingested import IngestedDataset, read_ingested
from segdata_etl.common.labels import load_taxonomy
from segdata_etl.common.release import INGEST_BUCKET
from segdata_etl.common.s3_objects import make_s3_client
from segdata_etl.label_maps.curated import CuratedSource, curated_source, load_curated
from segdata_etl.pool.index import PoolIndex, group_index, stored_ids
from segdata_etl.pool.ingest import GroupTables, IngestPlan, StagedIngest, write_ingest
from segdata_etl.pool.seed import read_version
from segdata_etl.pool.stage import FamilySnapshot, family_snapshot, now_utc
from segdata_etl.pool.verify import TABLES
from segdata_etl.splits.builder import write_outputs
from segdata_etl.splits.grouping import load_labels
from segdata_etl.splits.inputs import read_source_list
from segdata_etl.splits.leakage import LeakageReport
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import GitState, Publishable, clean_git_state, publishable_repo
from segdata_spec.layout import image_prefix
from segdata_spec.manifest import ImageStore, LabelMapping, Pin, SourceInfo
from segdata_spec.read import Taxonomy, VersionTables, open_tables
from segdata_spec.splits import read_split_file
from segdata_spec.sync import sync_tables
from segdata_spec.taxonomy import taxonomy_pin

_T = TypeVar("_T")


def _required(owner: object, name: str, value: _T | None) -> _T:
    """Return ``value``, refusing the null its runtime param resolves to when not given.

    Raises:
        ValueError: ``value`` is None; the message names the ``owner`` class and its argument ``name``.
    """
    if value is None:
        raise ValueError(
            f"{type(owner).__name__} needs `{name}`; set its runtime param with "
            "kedro run --params (see conf/base/catalog.yml)"
        )
    return value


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
        self,
        *,
        taxonomy_version: str | None,
        taxonomy_manifest_sha256: str | None,
        cache_dir: str,
    ) -> None:
        """Pin ``mermaid-benthic`` at ``taxonomy_version``, synced into ``cache_dir``."""
        self._pin = taxonomy_pin(
            _required(self, "taxonomy_version", taxonomy_version),
            _required(self, "taxonomy_manifest_sha256", taxonomy_manifest_sha256),
        )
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
        snapshot: The family's staged and published parts and registries, and its newest labels.
    """

    stems: frozenset[str]
    indexes: dict[str, PoolIndex]
    snapshot: FamilySnapshot


class PoolFamilyStateDataset(_LoadOnly):
    """The snapshot and pool indexes of ``family``'s staged and published groups, and its stems."""

    def __init__(self, *, family: str, stage_dir: str | None, cache_dir: str) -> None:
        """Read ``family`` from ``stage_dir`` first, then the bucket, syncing into ``cache_dir``."""
        self._family = family
        self._stage_dir = Path(_required(self, "stage_dir", stage_dir))
        self._cache_dir = Path(cache_dir)

    def load(self) -> PoolFamilyState:
        """Snapshot the family, list the image store and index every group that has a part."""
        client = make_s3_client()
        snapshot = family_snapshot(client, self._stage_dir, self._cache_dir, self._family)
        return PoolFamilyState(
            stems=stored_ids(client, image_prefix(self._family)),
            indexes={
                group: group_index(client, self._stage_dir, self._cache_dir, self._family, group)
                for group in sorted(snapshot.held.values())
            },
            snapshot=snapshot,
        )


class ClockDataset(_LoadOnly):
    """The current time, the ``created_at`` of every part and registry a run plans anew."""

    def load(self) -> datetime:
        """Read the clock."""
        return now_utc()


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
    """Everything an ingest stages: the masks, the groups, the labels and their provenance.

    ``mask_files`` holds the bytes of each mask to stage, by dataset-bucket key; the groups'
    uploads plan them.
    """

    mask_files: dict[str, bytes]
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


@dataclass(frozen=True)
class StagingPlan:
    """A staging request planned against the family's snapshot: what ``StagedIngestDataset`` writes.

    ``mask_files`` holds the bytes of each mask to stage, by dataset-bucket key.
    """

    mask_files: dict[str, bytes]
    source: SourceInfo
    command: str
    repo: Publishable
    ingest: IngestPlan


class StagedIngestDataset(AbstractDataset[StagingPlan, StagedIngest]):
    """A family's label registry and pool parts, staged write-once under ``stage_dir``.

    Saving writes the plan; loading returns what that save staged, so a later node can act on the
    emptied groups.
    """

    def __init__(self, *, stage_dir: str | None) -> None:
        """Stage under ``stage_dir``."""
        self._stage_dir = Path(_required(self, "stage_dir", stage_dir))
        self._staged: StagedIngest | None = None

    def save(self, data: StagingPlan) -> None:
        """Stage the masks, then the registry and the parts ``data`` plans.

        The masks are staged first, as the write deletes every staged upload no part plans.

        Raises:
            ObjectConflict: A staged mask file exists with other bytes.
        """
        for key, mask in data.mask_files.items():
            stage_bytes(self._stage_dir, key, mask)
        self._staged = write_ingest(
            self._stage_dir,
            data.ingest,
            source=data.source,
            command=data.command,
            repo=data.repo,
        )

    def load(self) -> StagedIngest:
        """Return what this run's save staged."""
        if self._staged is None:
            raise DatasetError("nothing was staged in this run")
        return self._staged

    def _describe(self) -> dict[str, Any]:
        return {"stage_dir": str(self._stage_dir)}


class CleanGitDataset(_LoadOnly):
    """The git state of the repo this package is in, refused unless its tracked files match HEAD."""

    def load(self) -> GitState:
        """Return the git state; raise ``DirtyTree`` when the tree is dirty."""
        return clean_git_state(Path(__file__).resolve().parent)


@dataclass(frozen=True)
class PinnedTables:
    """A dataset version's tables, synced without images, and the pin they were synced by."""

    pin: Pin
    version: VersionTables


class PinnedVersionTablesDataset(_LoadOnly):
    """The tables of ``dataset`` at the pinned version and manifest sha256."""

    def __init__(
        self,
        *,
        dataset: str,
        dataset_version: str | None,
        manifest_sha256: str | None,
        cache_dir: str,
    ) -> None:
        """Pin ``dataset`` at ``dataset_version``, synced into ``cache_dir``."""
        self._pin = Pin(
            name=dataset,
            version=_required(self, "dataset_version", dataset_version),
            manifest_sha256=_required(self, "manifest_sha256", manifest_sha256),
        )
        self._cache_dir = Path(cache_dir)

    def load(self) -> PinnedTables:
        """Sync the version's manifest and tables, and no image, then open them."""
        sync_tables(make_s3_client(), {self._pin.name: self._pin}, self._cache_dir)
        return PinnedTables(self._pin, open_tables(self._cache_dir, DATASET_BUCKET, self._pin))


class StagedOrPublishedVersionDataset(_LoadOnly):
    """The table bytes of a version read from ``stage_dir``, else synced from the bucket."""

    def __init__(
        self,
        *,
        dataset: str | None,
        dataset_version: str | None,
        manifest_sha256: str | None,
        stage_dir: str | None,
        cache_dir: str,
    ) -> None:
        """Pin ``dataset`` at ``dataset_version``; read ``stage_dir`` first, then sync into ``cache_dir``."""
        self._pin = Pin(
            name=_required(self, "dataset", dataset),
            version=_required(self, "dataset_version", dataset_version),
            manifest_sha256=_required(self, "manifest_sha256", manifest_sha256),
        )
        self._stage_dir = Path(_required(self, "stage_dir", stage_dir))
        self._cache_dir = Path(cache_dir)

    def load(self) -> dict[str, bytes]:
        """Return the bytes of each table of ``TABLES`` the version holds, by table name.

        Raises:
            ManifestNotFound: The version is neither staged nor published.
            PinMismatch: The manifest differs from the pin.
            ChecksumMismatch: A table differs from its manifest entry.
        """
        client = make_s3_client()
        _, tables = read_version(client, self._stage_dir, self._cache_dir, self._pin, TABLES)
        return tables


class _LocalFile(_LoadOnly):
    """A local file."""

    def __init__(self, *, path: str | None) -> None:
        """Read the file at ``path``."""
        self._path = Path(_required(self, "path", path))

    def _describe(self) -> dict[str, Any]:
        return {"path": str(self._path)}


class SourceListDataset(_LocalFile):
    """A list of source ids, one per line."""

    def load(self) -> set[int]:
        """Read the source ids; ``#`` starts a comment."""
        return read_source_list(self._path)


class NearDupLabelsDataset(_LocalFile):
    """The append-only near-duplicate pair labels CSV."""

    def load(self) -> pd.DataFrame:
        """Return the latest label per image pair."""
        return load_labels(self._path)


class CsvFrameDataset(_LocalFile):
    """A CSV read as a frame."""

    def load(self) -> pd.DataFrame:
        """Read the CSV."""
        return pd.read_csv(self._path)


class YamlDataset(_LocalFile):
    """A YAML file."""

    def load(self) -> Any:
        """Parse the YAML."""
        return yaml.safe_load(self._path.read_text())


class SplitFileDataset(_LocalFile):
    """A split file, validated by ``read_split_file``."""

    def load(self) -> pd.DataFrame:
        """Read and validate the split file."""
        return read_split_file(self._path).to_pandas()


class InputDigestsDataset(_LoadOnly):
    """The path and sha256 of each input file, keyed by the runtime param that names it."""

    def __init__(self, *, paths: dict[str, str | None]) -> None:
        """Hash each file of ``paths``, keyed by its runtime param."""
        self._paths = {name: _required(self, name, path) for name, path in paths.items()}

    def load(self) -> dict[str, dict[str, str]]:
        """Return ``{param: {path, sha256}}`` for each input file."""
        return {
            name: {"path": path, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
            for name, path in self._paths.items()
        }


@dataclass(frozen=True)
class SplitOutputs:
    """A built split: its table, summary, per-class distribution and meta."""

    split_table: pd.DataFrame
    summary: dict[str, Any]
    class_distribution: pd.DataFrame
    meta: dict[str, Any]


class SplitOutputsDataset(AbstractDataset[SplitOutputs, None]):
    """The split file, its meta, the class distribution and the summary, written to ``out_dir``."""

    def __init__(self, *, out_dir: str | None) -> None:
        """Write under ``out_dir``."""
        self._out_dir = Path(_required(self, "out_dir", out_dir))

    def save(self, data: SplitOutputs) -> None:
        """Write the outputs; raise ``ValueError`` when the written split file is invalid."""
        write_outputs(
            self._out_dir, data.split_table, data.summary, data.class_distribution, data.meta
        )

    def load(self) -> None:
        """Refuse: the outputs are only written."""
        raise DatasetError(f"{type(self).__name__} is write-only")

    def _describe(self) -> dict[str, Any]:
        return {"out_dir": str(self._out_dir)}


class LeakageCsvsDataset(AbstractDataset[LeakageReport, LeakageReport]):
    """A leakage report's three CSVs under ``out_dir``.

    Saving writes the CSVs; loading returns what this run saved, so a later node runs only once
    they exist.
    """

    def __init__(self, *, out_dir: str | None) -> None:
        """Write under ``out_dir``."""
        self._out_dir = Path(_required(self, "out_dir", out_dir))
        self._report: LeakageReport | None = None

    def save(self, data: LeakageReport) -> None:
        """Write the per-source, pair and spanning split_group CSVs."""
        self._out_dir.mkdir(parents=True, exist_ok=True)
        data.per_source.to_csv(self._out_dir / "leakage_per_source.csv", index=False)
        data.source_pairs.to_csv(self._out_dir / "leakage_pairs.csv", index=False)
        data.spanning_split_groups.to_csv(self._out_dir / "leakage_split_groups.csv", index=False)
        self._report = data

    def load(self) -> LeakageReport:
        """Return the report this run saved."""
        if self._report is None:
            raise DatasetError("no leakage report was saved in this run")
        return self._report

    def _describe(self) -> dict[str, Any]:
        return {"out_dir": str(self._out_dir)}


class ConsoleDataset(AbstractDataset[str, None]):
    """Standard output: saving prints the text."""

    def save(self, data: str) -> None:
        """Print ``data``."""
        print(data)

    def load(self) -> None:
        """Refuse: standard output is only written."""
        raise DatasetError(f"{type(self).__name__} is write-only")

    def _describe(self) -> dict[str, Any]:
        return {}
