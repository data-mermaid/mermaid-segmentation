"""Kedro datasets: the reads and writes of the Kedro pipelines, each wrapping an existing helper.

Every dataset builds its S3 client with ``make_s3_client`` at load or save time, so a test swaps
in a fake by patching this module's ``make_s3_client``. Kedro wraps any error raised here in a
``DatasetError`` whose ``__cause__`` is the original exception.

Every runtime param in the catalog resolves to null when ``--params`` omits it, so each dataset
refuses, through ``_required``, a null value it needs.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any, Literal, TypeVar

import pandas as pd
import pyarrow as pa
import yaml
from botocore.exceptions import ClientError
from huggingface_hub import hf_hub_download
from kedro.io import AbstractDataset, DatasetError

from segdata_etl.common.copy_plan import StagedFile, stage_bytes
from segdata_etl.common.featurevector import GatheredFeatures, read_extractor_spec, stage_features
from segdata_etl.common.ingested import IngestedDataset, read_ingested
from segdata_etl.common.labels import load_taxonomy
from segdata_etl.common.manifest import IngestManifest
from segdata_etl.common.release import INGEST_BUCKET, S3Target, ingest_prefix, put_raw_release
from segdata_etl.common.s3_objects import SourceChanged, make_s3_client
from segdata_etl.common.stage import ETL_PACKAGE, stage_version
from segdata_etl.common.versions import image_store
from segdata_etl.datasets import coralscapes_v2, hf_dense, mermaid, ucsd_mosaics
from segdata_etl.datasets.coralnet import ingest as coralnet_ingest
from segdata_etl.datasets.coralnet.config import DEFAULT_OUTPUT_S3_PREFIX, get_bucket, get_prefix
from segdata_etl.datasets.coralnet.io import compute_version_tag
from segdata_etl.datasets.coralnet.known_exclusions import KnownExclusion, load_known_exclusions
from segdata_etl.datasets.hf_dense import DenseSource
from segdata_etl.datasets.mermaid import AnnotationsFile
from segdata_etl.label_maps.coralnet_api import (
    CoralNetLabelMappings,
    fetch_coralnet_label_mappings,
)
from segdata_etl.label_maps.curated import (
    CuratedKey,
    CuratedSource,
    curated_source,
    load_curated,
)
from segdata_etl.pool.index import PoolIndex, group_index, stored_ids
from segdata_etl.pool.ingest import (
    GroupTables,
    IngestPlan,
    StagedIngest,
    stage_ingest,
    write_ingest,
)
from segdata_etl.pool.seed import read_version
from segdata_etl.pool.selection import SelectionConfig, read_named_files
from segdata_etl.pool.stage import (
    FamilySnapshot,
    PartPlan,
    RegistryPlan,
    family_snapshot,
    now_utc,
    write_part,
    write_registry,
)
from segdata_etl.pool.verify import TABLES
from segdata_etl.splits.builder import write_outputs
from segdata_etl.splits.grouping import load_labels
from segdata_etl.splits.inputs import read_source_list
from segdata_etl.splits.leakage import LeakageReport
from segdata_spec import DATASET_BUCKET
from segdata_spec import git as spec_git
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState, Publishable, clean_git_state, publishable_repo
from segdata_spec.layout import image_prefix
from segdata_spec.manifest import (
    ImageStore,
    IngestRef,
    LabelMapping,
    Manifest,
    Pin,
    RegistryRef,
    Selection,
    SourceInfo,
)
from segdata_spec.read import Taxonomy, VersionTables, open_tables
from segdata_spec.s3 import crc64nvme_b64, get_bytes, is_not_found
from segdata_spec.schema import (
    IMAGES_TABLE,
    LABEL_COUNTS_TABLE,
    LABELS_TABLE,
    POINTS_TABLE,
    DatasetTables,
)
from segdata_spec.splits import read_split_file
from segdata_spec.sync import sync_tables
from segdata_spec.taxonomy import taxonomy_pin

_T = TypeVar("_T")

logger = logging.getLogger(__name__)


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


class MermaidAnnotationsDataset(_LoadOnly):
    """MERMAID's confirmed annotations parquet at ``uri``, read as one object version."""

    def __init__(self, *, uri: str) -> None:
        """Read the parquet at ``uri``."""
        self._uri = uri

    def load(self) -> AnnotationsFile:
        """HEAD the parquet, then GET exactly that version.

        Raises:
            AnnotationsChanged: The object was replaced between the HEAD and the GET.
        """
        return mermaid.read_annotations(make_s3_client(), self._uri)

    def _describe(self) -> dict[str, Any]:
        return {"uri": self._uri}


@dataclass(frozen=True)
class CuratedMap:
    """A dataset's curated label map, keyed by class name or label id, and its CSV's provenance."""

    table: pa.Table
    source: CuratedSource


class CuratedLabelMapDataset(_LoadOnly):
    """The curated label map shipped with the package for ``dataset``, its rows keyed by ``key``."""

    def __init__(self, *, dataset: str, key: CuratedKey) -> None:
        """Read ``dataset``'s files, each row keyed by ``key``."""
        self._dataset = dataset
        self._key: CuratedKey = key

    def load(self) -> CuratedMap:
        """Read the curated CSV and its provenance."""
        return CuratedMap(load_curated(self._dataset, key=self._key), curated_source(self._dataset))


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


# The Hugging Face dense datasets, by name.
DENSE_SOURCES: dict[str, DenseSource] = {
    source.dataset: source for source in (coralscapes_v2.SOURCE, ucsd_mosaics.SOURCE)
}


@dataclass(frozen=True)
class HfShards:
    """A dense dataset's shards at its pinned revision, downloaded, and its parsed vocabulary.

    Attributes:
        source: The dataset and its reading of rows and vocabulary.
        shards: The local path and split of each shard, in shard name order.
        vocab: The native label names by label id.
    """

    source: DenseSource
    shards: list[tuple[str, str]]
    vocab: dict[int, str]

    def iter_rows(self, columns: Sequence[str]) -> Iterator[tuple[str, dict[str, Any]]]:
        """Yield each row's split and its ``columns``, reading the shards a batch at a time."""
        for local, split in self.shards:
            for rows in hf_dense.batches(local, columns):
                for row in rows:
                    yield split, row


class HfShardsDataset(_LoadOnly):
    """The shards and vocabulary of ``dataset`` at the revision its module pins."""

    def __init__(self, *, dataset: str) -> None:
        """Read the Hugging Face dense dataset ``dataset``."""
        self._source = DENSE_SOURCES[dataset]

    def load(self) -> HfShards:
        """Check the repo's shard listing, then download the vocabulary and every shard.

        Raises:
            ValueError: No shard matches, or a stray parquet sits in the shard directory.
        """
        source = self._source
        names = hf_dense.shards_or_raise(
            hf_dense.list_repo_files(source.repo, source.revision), source
        )
        vocab_path = hf_hub_download(
            source.repo, source.vocab_file, repo_type="dataset", revision=source.revision
        )
        shards = [
            (
                hf_hub_download(source.repo, name, repo_type="dataset", revision=source.revision),
                split,
            )
            for name, split in names
        ]
        return HfShards(source, shards, source.parse_vocab(Path(vocab_path).read_bytes()))

    def _describe(self) -> dict[str, Any]:
        return {"dataset": self._source.dataset}


@dataclass(frozen=True)
class ShardObject:
    """An image or mask staged from its shard row: the row's column and its planned upload."""

    column: Literal["image", "label"]
    file: StagedFile


@dataclass(frozen=True)
class HfStagingPlan:
    """A dense dataset's staging plan, and where in its shards each unpooled object is.

    Attributes:
        plan: The registry and parts to stage.
        shards: The shards to read the objects' bytes from.
        ids: The image id of each row's ``(group, stem)``.
        objects: The unpooled image and mask of each image id that stages any.
    """

    plan: StagingPlan
    shards: HfShards
    ids: dict[tuple[str, str], str]
    objects: dict[str, list[ShardObject]]


class HfStagedIngestDataset(AbstractDataset[HfStagingPlan, StagedIngest]):
    """A dense dataset's unpooled objects, label registry and pool parts, staged under ``stage_dir``.

    Saving reads the shards a second time for the objects' bytes; loading returns what that save
    staged, so a later node can act on the emptied groups.
    """

    def __init__(self, *, stage_dir: str | None) -> None:
        """Stage under ``stage_dir``."""
        self._stage_dir = Path(_required(self, "stage_dir", stage_dir))
        self._staged = StagedIngestDataset(stage_dir=stage_dir)

    def save(self, data: HfStagingPlan) -> None:
        """Stage each planned object from its shard row, then the registry and the parts.

        Raises:
            SourceChanged: An object's bytes differ from the CRC64NVME the plan was made with.
            ObjectConflict: A staged file exists with other bytes.
        """
        source = data.shards.source
        for split, row in data.shards.iter_rows((*source.meta_columns, "image", "label")):
            info = source.describe(row, split)
            image_id = data.ids[(info.group, info.stem)]
            # A dropped row, or one whose image and mask are pooled, stages nothing.
            if image_id in data.objects:
                self._stage_row(data.objects[image_id], row)
        self._staged.save(data.plan)

    def _stage_row(self, objects: Sequence[ShardObject], row: dict[str, Any]) -> None:
        """Stage each of ``objects`` from ``row``, its bytes checked against the planned CRC64NVME."""
        for obj in objects:
            blob = row[obj.column]["bytes"]
            if crc64nvme_b64(blob) != obj.file.crc64nvme:
                raise SourceChanged(f"{obj.file.key}: the shard bytes differ from the planned ones")
            stage_bytes(self._stage_dir, obj.file.key, blob)

    def load(self) -> StagedIngest:
        """Return what this run's save staged."""
        return self._staged.load()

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
        dataset: str | None,
        dataset_version: str | None,
        manifest_sha256: str | None,
        cache_dir: str,
    ) -> None:
        """Pin ``dataset`` at ``dataset_version``, synced into ``cache_dir``."""
        self._pin = Pin(
            name=_required(self, "dataset", dataset),
            version=_required(self, "dataset_version", dataset_version),
            manifest_sha256=_required(self, "manifest_sha256", manifest_sha256),
        )
        self._cache_dir = Path(cache_dir)

    def load(self) -> PinnedTables:
        """Sync the version's manifest and tables, and no image, then open them."""
        sync_tables(make_s3_client(), {self._pin.name: self._pin}, self._cache_dir)
        return PinnedTables(self._pin, open_tables(self._cache_dir, DATASET_BUCKET, self._pin))


class _StagedOrPublishedVersion(_LoadOnly):
    """A pinned version read from ``stage_dir``, else synced from the bucket."""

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

    def _read(self, tables: Sequence[str]) -> tuple[Manifest, dict[str, bytes]]:
        """Return the manifest and the bytes of each table of ``tables`` the version holds.

        Raises:
            ManifestNotFound: The version is neither staged nor published.
            PinMismatch: The manifest differs from the pin.
            ChecksumMismatch: A table differs from its manifest entry.
        """
        return read_version(make_s3_client(), self._stage_dir, self._cache_dir, self._pin, tables)


class StagedOrPublishedVersionDataset(_StagedOrPublishedVersion):
    """The table bytes of a version read from ``stage_dir``, else synced from the bucket."""

    def load(self) -> dict[str, bytes]:
        """Return the bytes of each table of ``TABLES`` the version holds, by table name.

        Raises:
            ManifestNotFound: The version is neither staged nor published.
            PinMismatch: The manifest differs from the pin.
            ChecksumMismatch: A table differs from its manifest entry.
        """
        _, tables = self._read(TABLES)
        return tables


@dataclass(frozen=True)
class PinnedVersion:
    """A version's pin, its manifest and the bytes of the tables it was read for, by table name."""

    pin: Pin
    manifest: Manifest
    tables: dict[str, bytes]


# The tables a seed splits into pool parts and a label registry.
SEED_TABLES = (IMAGES_TABLE, POINTS_TABLE, LABELS_TABLE, LABEL_COUNTS_TABLE)


class SeedVersionDataset(_StagedOrPublishedVersion):
    """The version a seed splits: its manifest and table bytes, read from ``stage_dir`` first."""

    def load(self) -> PinnedVersion:
        """Return the pin, the manifest and the bytes of each table of ``SEED_TABLES`` it holds.

        Raises:
            ManifestNotFound: The version is neither staged nor published.
            PinMismatch: The manifest differs from the pin.
            ChecksumMismatch: A table differs from its manifest entry.
        """
        manifest, tables = self._read(SEED_TABLES)
        return PinnedVersion(self._pin, manifest, tables)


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


@dataclass(frozen=True)
class LoadedSelection:
    """A committed selection: its repo-relative path, bytes and config, and its named files' bytes.

    ``files`` holds the bytes of every file the config names, by repo-relative path.
    """

    path: str
    data: bytes
    config: SelectionConfig
    files: dict[str, bytes]


class SelectionDataset(_LoadOnly):
    """The selection YAML at ``selection`` relative to the repo root, with the files it names.

    The argument is not named ``path``: Kedro resolves a ``path`` against the project directory.
    """

    def __init__(self, *, selection: str | None) -> None:
        """Read the selection at repo-relative ``selection``."""
        self._path = _required(self, "selection", selection)

    def load(self) -> LoadedSelection:
        """Read and parse the selection, then read every file it names.

        Raises:
            FileNotFoundError: No repo root holding ``uv.lock`` is found.
            PublishRefused: The selection or a file it names is not a tracked file of the repo.
            pydantic.ValidationError: The selection YAML has an unknown, missing or invalid key.
        """
        root = spec_git.find_repo_root(Path(__file__).resolve().parent)
        path = root / self._path
        if not spec_git.is_tracked(root, path):
            raise PublishRefused(f"selection {path} is not committed in {root}")
        data = path.read_bytes()
        cfg = SelectionConfig.model_validate(yaml.safe_load(data))
        return LoadedSelection(
            path=path.relative_to(root).as_posix(),
            data=data,
            config=cfg,
            files=read_named_files(root, cfg),
        )

    def _describe(self) -> dict[str, Any]:
        return {"selection": self._path}


@dataclass(frozen=True)
class VersionPlan:
    """Everything ``stage_version`` stages a dataset version from, apart from the S3 client."""

    repo: Publishable
    dataset: str
    kind: Literal["points", "dense"]
    tables: DatasetTables
    image_store: ImageStore
    etl_command: str
    source: SourceInfo
    label_mapping: LabelMapping | None
    dropped: dict[str, int]
    taxonomy: Pin | None
    pool: str
    ingests: list[IngestRef]
    labels_ingest: RegistryRef
    selection: Selection


class StagedVersionDataset(AbstractDataset[VersionPlan, None]):
    """A dataset version staged under ``stage_dir`` by ``stage_version``."""

    def __init__(self, *, stage_dir: str | None) -> None:
        """Stage under ``stage_dir``."""
        self._stage_dir = Path(_required(self, "stage_dir", stage_dir))

    def save(self, data: VersionPlan) -> None:
        """Name the version against the stage dir and the bucket, stage it and print it.

        Raises:
            SchemaValidationError: A table fails its schema or the cross-table rules.
            PublishRefused: The version is already staged.
            ObjectExists: A staged table exists with other bytes.
        """
        stage_version(
            self._stage_dir,
            repo=data.repo,
            client=make_s3_client(),
            dataset=data.dataset,
            kind=data.kind,
            tables=data.tables,
            image_store=data.image_store,
            etl_command=data.etl_command,
            source=data.source,
            label_mapping=data.label_mapping,
            dropped=data.dropped,
            taxonomy=data.taxonomy,
            pool=data.pool,
            ingests=data.ingests,
            labels_ingest=data.labels_ingest,
            selection=data.selection,
        )

    def load(self) -> None:
        """Refuse: the version is only written."""
        raise DatasetError(f"{type(self).__name__} is write-only")

    def _describe(self) -> dict[str, Any]:
        return {"stage_dir": str(self._stage_dir)}


@dataclass(frozen=True)
class SeedPlan:
    """Everything a seed stages: the planned registry and parts, their provenance and selection.

    ``selection`` is the pinned selection that resolves the planned parts and registry.
    """

    registry: RegistryPlan
    parts: list[PartPlan]
    source: SourceInfo
    command: str
    repo: Publishable
    selection: SelectionConfig


class SeedStageDataset(AbstractDataset[SeedPlan, None]):
    """A seed's label registry and pool parts staged under ``stage_dir``, and its selection YAML.

    The selection is written to ``selection_out`` relative to the repo root, as selections are
    committed there.
    """

    def __init__(self, *, stage_dir: str | None, selection_out: str | None) -> None:
        """Stage under ``stage_dir``; write the selection to repo-relative ``selection_out``."""
        self._stage_dir = Path(_required(self, "stage_dir", stage_dir))
        self._selection_out = _required(self, "selection_out", selection_out)

    def save(self, data: SeedPlan) -> None:
        """Stage the registry, then every part, then write the selection YAML.

        Raises:
            FileNotFoundError: No repo root holding ``uv.lock`` is found.
            PublishRefused: ``data.repo`` is dirty or unpushed.
            ObjectExists: A staged file already exists with different bytes.
        """
        family = data.selection.family
        write_registry(
            self._stage_dir,
            data.registry,
            family=family,
            source=data.source,
            etl_package=ETL_PACKAGE,
            etl_command=data.command,
            repo=data.repo,
        )
        for part in data.parts:
            write_part(
                self._stage_dir,
                part,
                family=family,
                source=data.source,
                etl_package=ETL_PACKAGE,
                etl_command=data.command,
                repo=data.repo,
            )
        root = spec_git.find_repo_root(Path(__file__).resolve().parent)
        (root / self._selection_out).write_text(
            yaml.safe_dump(data.selection.model_dump(mode="json"), sort_keys=False)
        )

    def load(self) -> None:
        """Refuse: the seed is only written."""
        raise DatasetError(f"{type(self).__name__} is write-only")

    def _describe(self) -> dict[str, Any]:
        return {"stage_dir": str(self._stage_dir), "selection_out": self._selection_out}


class CoralNetMappingsApiDataset(_LoadOnly):
    """The live CoralNet rows of the MERMAID LabelMapping API."""

    def load(self) -> CoralNetLabelMappings:
        """Fetch every CoralNet label mapping; network and HTTP errors propagate."""
        return fetch_coralnet_label_mappings()


class RepoTextDataset(AbstractDataset[str, None]):
    """Text written to ``target`` relative to the repo root, as committed files are."""

    def __init__(self, *, target: str | None) -> None:
        """Write to repo-relative ``target``."""
        self._target = _required(self, "target", target)

    def save(self, data: str) -> None:
        """Write ``data`` to ``target``.

        Raises:
            FileNotFoundError: No repo root holding ``uv.lock`` is found, or ``target``'s directory is missing.
        """
        root = spec_git.find_repo_root(Path(__file__).resolve().parent)
        (root / self._target).write_text(data, encoding="utf-8")

    def load(self) -> None:
        """Refuse: the text is only written."""
        raise DatasetError(f"{type(self).__name__} is write-only")

    def _describe(self) -> dict[str, Any]:
        return {"target": self._target}


class ExtractorSpecDataset(_LoadOnly):
    """The extractor spec JSON at the absolute path ``extractor_spec``.

    The argument is not named ``path``: Kedro resolves a ``path`` against the project directory.
    """

    def __init__(self, *, extractor_spec: str | None) -> None:
        """Read the spec at ``extractor_spec``."""
        self._path = Path(_required(self, "extractor_spec", extractor_spec))

    def load(self) -> dict[str, Any]:
        """Read the spec.

        Raises:
            ValueError: ``extractor_spec`` is not absolute, or the spec is not a JSON object or
                lacks an identity key.
        """
        if not self._path.is_absolute():
            raise ValueError(f"extractor_spec {self._path} is not an absolute path")
        return read_extractor_spec(self._path)

    def _describe(self) -> dict[str, Any]:
        return {"extractor_spec": str(self._path)}


@dataclass(frozen=True)
class AttachPlan:
    """Everything a feature set attach stages: the gathered vectors and the set's provenance."""

    gathered: GatheredFeatures
    pin: Pin
    family: str
    extractor: dict[str, Any]
    allow_missing: bool
    command: str
    repo: Publishable


class StagedFeatureSetDataset(AbstractDataset[AttachPlan, None]):
    """A feature set and its ``copies.jsonl`` staged under ``stage_dir``, from tables in ``cache_dir``."""

    def __init__(self, *, stage_dir: str | None, cache_dir: str) -> None:
        """Stage under ``stage_dir``; read the version manifest from ``cache_dir``."""
        self._stage_dir = Path(_required(self, "stage_dir", stage_dir))
        self._cache_dir = Path(cache_dir)

    def save(self, data: AttachPlan) -> None:
        """Stage the set and its copy plan, then log the counts.

        Raises:
            PublishRefused: ``data.repo`` is dirty or unpushed, or the set is already staged.
            ManifestNotFound: ``cache_dir`` does not hold the version manifest.
            FeatureIndexInvalid: The index leaves images out without ``allow_missing``.
            ObjectExists: A staged file exists with other bytes.
        """
        feature_pin = stage_features(
            self._stage_dir,
            data.gathered,
            dataset_dirs=(self._cache_dir,),
            dataset=data.pin,
            family=data.family,
            extractor=data.extractor,
            allow_missing=data.allow_missing,
            command=data.command,
            repo=data.repo,
        )
        logger.info(
            "staged %s of %s %s (set manifest sha256 %s): %d to copy, %d adopted, %d missing",
            data.family,
            data.pin.name,
            data.pin.version,
            feature_pin.manifest_sha256,
            len(data.gathered.copies),
            data.gathered.adopted,
            data.gathered.missing,
        )

    def load(self) -> None:
        """Refuse: the feature set is only written."""
        raise DatasetError(f"{type(self).__name__} is write-only")

    def _describe(self) -> dict[str, Any]:
        return {"stage_dir": str(self._stage_dir), "cache_dir": str(self._cache_dir)}


@dataclass(frozen=True)
class ScrapeLocation:
    """The bucket and key prefix of the scraped CoralNet sources; build outputs go to the bucket too."""

    bucket: str
    prefix: str


class CoralNetScrapeDataset(_LoadOnly):
    """The scrape location, from ``MERMAID_CORALNET_BUCKET`` and ``MERMAID_CORALNET_PREFIX``."""

    def load(self) -> ScrapeLocation:
        """Read the environment.

        Raises:
            ValueError: The bucket is unset or empty, or the prefix is empty.
        """
        return ScrapeLocation(get_bucket(), get_prefix())


class DefaultVersionTagDataset(_LoadOnly):
    """The CoralNet build's default version tag: ``YYYYMMDD_<sha>`` from the UTC date and git HEAD."""

    def load(self) -> str:
        """Read the clock and git HEAD."""
        return compute_version_tag(None)


class KnownExclusionsDataset(_LoadOnly):
    """The packaged ``known_exclusions.csv``, keyed by source id."""

    def load(self) -> dict[int, KnownExclusion]:
        """Read and check the file."""
        return load_known_exclusions()


def coralnet_build_file(out_dir: Path, version: str, kind: str, suffix: str = "parquet") -> Path:
    """Return the path of a CoralNet build run's ``coralnet_<kind>_<version>.<suffix>`` in ``out_dir``."""
    return out_dir / f"coralnet_{kind}_{version}.{suffix}"


def checked_version_tag(version_tag: Any) -> str | None:
    """Return the ``version_tag`` param, refusing a value that did not arrive as a string.

    Raises:
        ValueError: ``version_tag`` is neither None nor a string.
    """
    # --params parses a tag such as 20261207_1234567 as the int 202612071234567.
    if version_tag is not None and not isinstance(version_tag, str):
        raise ValueError(
            f"version_tag must be a string, not {version_tag!r}; quote a tag that YAML reads as "
            "a number, and quote the whole option so the shell keeps the inner quotes, as in "
            "\"--params=source_ids='12',version_tag='20261207_1234567'\""
        )
    return version_tag


@dataclass(frozen=True)
class CoralNetBuildRun:
    """One CoralNet build run's settings, checked: every stage writes under ``out_dir``."""

    version: str
    # <output_dir>/<version>
    out_dir: Path
    # None builds every s<id>/ folder under the scrape prefix.
    source_ids: tuple[int, ...] | None
    overwrite: bool
    workers: int

    def path(self, kind: str, suffix: str = "parquet") -> Path:
        """Return this run's local ``coralnet_<kind>_<version>.<suffix>``."""
        return coralnet_build_file(self.out_dir, self.version, kind, suffix)


class CheckedAnnotationsDataset(AbstractDataset[str, pd.DataFrame]):
    """The annotations parquet the images stage reads.

    The annotations stage saves its parquet's path once its check and upload pass. When that stage
    is not in the run (``--namespaces=coralnet_build.images``), the parquet is read from its upload
    under ``etl-outputs/coralnet/<version_tag>/`` in the scrape bucket, so ``version_tag`` is then
    required. Only a passed annotations stage uploads, so the local file is not read.
    """

    def __init__(self, *, version_tag: Any) -> None:
        """Read the upload for ``version_tag`` when no path is saved in this run."""
        self._version_tag = version_tag
        self._checked: str | None = None

    def save(self, data: str) -> None:
        """Record the path of the parquet this run checked and uploaded."""
        self._checked = data

    def load(self) -> pd.DataFrame:
        """Read the recorded parquet, else the one uploaded under ``etl-outputs/coralnet/<version_tag>/``.

        Raises:
            ValueError: No parquet is recorded, and ``version_tag`` is not given or not a string, or
                the parquet is not uploaded under ``etl-outputs/coralnet/<version_tag>/``.
            botocore.exceptions.ClientError: The GET failed other than for a missing object.
        """
        if self._checked is not None:
            return pd.read_parquet(self._checked)
        version = _required(self, "version_tag", checked_version_tag(self._version_tag))
        name = coralnet_build_file(Path(), version, "annotations").name
        bucket = get_bucket()
        key = f"{DEFAULT_OUTPUT_S3_PREFIX}/{version}/{name}"
        try:
            body = get_bytes(make_s3_client(), bucket, key)
        except ClientError as exc:
            if not is_not_found(exc):
                raise
            raise ValueError(
                f"s3://{bucket}/{key} does not exist; the annotations stage must pass before "
                "the images stage runs alone"
            ) from exc
        return pd.read_parquet(BytesIO(body))

    def _describe(self) -> dict[str, Any]:
        return {"version_tag": self._version_tag}


@dataclass(frozen=True)
class CoralNetIngestRun:
    """One CoralNet pool ingest's params, checked."""

    build_run: str
    # None ingests every source of the build run.
    source_ids: tuple[int, ...] | None
    workers: int


@dataclass(frozen=True)
class CoralNetIngestPlan:
    """What ``CoralNetStagedIngestDataset`` streams: the build run, its sources and the labels.

    ``revisions`` holds each source's marker ``completed_at``, ``skipped`` the image ids each
    source's marker lists as skipped, and ``checkpoints`` the directory of the per-source probe
    checkpoints.
    """

    build: coralnet_ingest.BuildTables
    scrape: ScrapeLocation
    revisions: dict[int, str]
    skipped: dict[int, frozenset[str]]
    labels: pa.Table
    snapshot: FamilySnapshot
    workers: int
    cache_dir: Path
    checkpoints: Path
    source: SourceInfo
    command: str
    repo: Publishable


class CoralNetStagedIngestDataset(AbstractDataset[CoralNetIngestPlan, StagedIngest]):
    """The ``coralnet`` label registry and one pool part per source, staged under ``stage_dir``.

    Saving stages the registry, then streams the sources: each is indexed, probed and staged
    before the next is read. Loading returns what that save staged, so a later node can act on
    the emptied groups.
    """

    def __init__(self, *, stage_dir: str | None) -> None:
        """Stage under ``stage_dir``."""
        self._stage_dir = Path(_required(self, "stage_dir", stage_dir))
        self._staged: StagedIngest | None = None

    def save(self, data: CoralNetIngestPlan) -> None:
        """Stage the registry, then each source's part as soon as it is probed.

        Raises:
            SchemaValidationError: The labels do not extend the newest label registry.
            SourceChanged: An original was replaced between its HEAD and its read.
        """
        client = make_s3_client(workers=data.workers)
        self._staged = stage_ingest(
            data.snapshot,
            self._stage_dir,
            kind="points",
            groups=coralnet_ingest._source_groups(
                client,
                data.build,
                data.revisions,
                data.skipped,
                stage_dir=self._stage_dir,
                cache_dir=data.cache_dir,
                bucket=data.scrape.bucket,
                prefix=data.scrape.prefix,
                workers=data.workers,
                checkpoints=data.checkpoints,
            ),
            labels=data.labels,
            label_mapping=None,
            taxonomy=None,
            image_store=image_store(DATASET_BUCKET, coralnet_ingest.FAMILY),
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


@dataclass(frozen=True)
class RawIngestRun:
    """One raw ingest's params, checked: ``data_dir`` is absolute."""

    data_dir: Path
    overwrite: bool
    skip_existing: bool
    workers: int


class RawTargetDataset(_LoadOnly):
    """The ingest bucket and the key prefix that ``dataset``'s raw release is published under."""

    def __init__(self, *, dataset: str) -> None:
        """Publish ``dataset``."""
        self._dataset = dataset

    def load(self) -> S3Target:
        """Return the target."""
        return S3Target(INGEST_BUCKET, ingest_prefix(self._dataset), dry_run=False)

    def _describe(self) -> dict[str, Any]:
        return {"dataset": self._dataset}


@dataclass(frozen=True)
class RawRelease:
    """A raw release's files, and the target they are written to."""

    target: S3Target
    dataset_name: str
    annotations: pd.DataFrame
    sort_by: list[str]
    classes: dict[str, Any]
    colors: dict[str, Any]
    manifest: IngestManifest
    overwrite: bool


class RawReleaseDataset(AbstractDataset[RawRelease, None]):
    """A raw release: the annotations parquet, classes, colours, and the manifest last."""

    def save(self, data: RawRelease) -> None:
        """Write the release.

        Raises:
            FileExistsError: A release file exists and ``data.overwrite`` is false.
        """
        put_raw_release(
            make_s3_client(),
            data.target,
            dataset_name=data.dataset_name,
            annotations=data.annotations,
            sort_by=data.sort_by,
            classes=data.classes,
            colors=data.colors,
            manifest=data.manifest,
            overwrite=data.overwrite,
        )

    def load(self) -> None:
        """Refuse: the release is only written."""
        raise DatasetError(f"{type(self).__name__} is write-only")

    def _describe(self) -> dict[str, Any]:
        return {}
