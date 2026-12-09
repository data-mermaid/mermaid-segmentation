"""Pydantic models for ``manifest.json`` (datasets) and the taxonomy manifest."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    SerializerFunctionWrapHandler,
    StringConstraints,
    model_serializer,
    model_validator,
)

from segdata_spec.errors import ChecksumMismatch, PinMismatch

# YYYYMMDD-<etl git sha7>, with -N for a second build on the same day.
Version = Annotated[str, StringConstraints(pattern=r"^\d{8}-[0-9a-f]{7}(-\d+)?$")]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Pin(_Model):
    """A data-config reference to one exact version of a dataset or the taxonomy."""

    name: str
    version: Version
    manifest_sha256: str


class ParentRef(_Model):
    """The version a dataset version was built from."""

    dataset: str
    version: Version
    manifest_sha256: str


# Keys a schema_version 1 manifest never carries, and keys a version 2 or 3 manifest never carries.
_V2_ONLY_KEYS = ("pool", "ingests", "labels_ingest", "selection")
_V1_ONLY_KEYS = ("parents", "diff_from_parent")


# Empty, or ending in "/" so ``prefix + key`` concatenates into a valid S3 key.
KeyPrefix = Annotated[str, StringConstraints(pattern=r"^(.*/)?$")]


class ImageStore(_Model):
    """Where a version's image and mask files live."""

    bucket: str
    prefix: KeyPrefix
    owner: Literal["segdata", "external"]


class EtlInfo(_Model):
    """The code state that produced a version."""

    package: str
    command: str
    git_sha: str
    git_dirty: bool
    uv_lock_sha256: str


class SourceInfo(_Model):
    """Where the data came from."""

    type: str
    uri: str
    revision: str
    citation: str | None = None
    license: str | None = None


class LabelMapping(_Model):
    """Provenance of the native-label to MERMAID mapping in ``labels.parquet``."""

    source: Literal["mermaid_api", "curated", "identity", "cleaned_up_rerun_json"]
    sha256: str
    n_labels: int
    n_mapped: int
    fetched_at: datetime | None = None
    git_ref: str | None = None
    path: str | None = None
    blob: str | None = None
    n_unresolved: int | None = None


class FileEntry(_Model):
    """Checksum, size and row count of one published table."""

    sha256: str
    bytes: int
    rows: int


def check_file_entry(entry: FileEntry, data: bytes | None, what: str) -> bytes:
    """Return ``data`` once it matches ``entry``'s size and sha256; ``None`` is a missing file.

    Raises:
        ChecksumMismatch: ``data`` is None, or its length or sha256 differs from ``entry``.
    """
    if data is None:
        raise ChecksumMismatch(f"{what} is missing")
    if len(data) != entry.bytes or hashlib.sha256(data).hexdigest() != entry.sha256:
        raise ChecksumMismatch(f"{what} does not match its manifest")
    return data


class Stats(_Model):
    """Counts over a version's tables, with every dropped row category."""

    n_images: int
    n_points: int
    n_groups: int
    image_bytes: int
    dropped: dict[str, int]


class DiffFromParent(_Model):
    """Change against the first parent version."""

    images_added: int
    images_removed: int
    images_changed: int
    points_added: int
    points_removed: int


class IngestRef(_Model):
    """One pool part a version is resolved from."""

    group: str
    ingest_id: str
    # sha256 of the part's ``ingest.json``.
    sha256: str


class RegistryRef(_Model):
    """The label registry a version is resolved with."""

    ingest_id: str
    # sha256 of the registry's ``ingest.json``.
    sha256: str


class Selection(_Model):
    """The committed selection config a version is resolved by."""

    path: str
    git_sha: str
    # Of the resolved selection: the config and every file it names.
    sha256: str
    policy: Literal["latest", "pinned"]


class Manifest(_Model):
    """``manifest.json`` of a dataset version; its sha256 is the version's pin."""

    # 1: built from parents. 2 and 3: resolved from the pool; 2 records ``labels_ingest`` as a
    # bare ingest id, 3 as a ``RegistryRef``.
    schema_version: Literal[1, 2, 3]
    dataset: str
    version: Version
    kind: Literal["points", "dense"]
    created_at: datetime
    image_store: ImageStore
    etl: EtlInfo
    source: SourceInfo
    parents: tuple[ParentRef, ...] = ()
    label_mapping: LabelMapping | None = None
    files: dict[str, FileEntry]
    stats: Stats
    diff_from_parent: DiffFromParent | None = None
    taxonomy: Pin | None = None
    pool: str | None = None
    ingests: tuple[IngestRef, ...] = ()
    labels_ingest: RegistryRef | str | None = None
    selection: Selection | None = None

    @model_validator(mode="after")
    def _check_schema_fields(self) -> Self:
        """Refuse pool fields on version 1, and parent fields or missing pool fields on 2 and 3.

        Also refuse a ``labels_ingest`` of the other pooled version's form.
        """
        has_pool_field = (
            self.pool is not None
            or bool(self.ingests)
            or self.labels_ingest is not None
            or self.selection is not None
        )
        version = self.schema_version
        if version == 1:
            if has_pool_field:
                raise ValueError(f"a schema_version 1 manifest cannot set {_V2_ONLY_KEYS}")
            return self
        if self.parents or self.diff_from_parent is not None:
            raise ValueError(f"a schema_version {version} manifest cannot set {_V1_ONLY_KEYS}")
        if (
            self.pool is None
            or not self.ingests
            or self.labels_ingest is None
            or self.selection is None
        ):
            raise ValueError(
                f"a schema_version {version} manifest requires every one of {_V2_ONLY_KEYS}"
            )
        if version == 2 and not isinstance(self.labels_ingest, str):
            raise ValueError("a schema_version 2 manifest's labels_ingest is a bare ingest id")
        if version == 3 and not isinstance(self.labels_ingest, RegistryRef):
            raise ValueError("a schema_version 3 manifest's labels_ingest is a RegistryRef")
        return self

    @model_serializer(mode="wrap")
    def _omit_absent(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """Leave out an unset ``taxonomy`` and the other schema version's keys.

        Version 1 manifests then keep their published bytes.
        """
        data: dict[str, Any] = handler(self)
        if self.taxonomy is None:
            data.pop("taxonomy", None)
        for key in _V2_ONLY_KEYS if self.schema_version == 1 else _V1_ONLY_KEYS:
            data.pop(key, None)
        return data


class TaxonomyManifest(_Model):
    """``manifest.json`` of a taxonomy version."""

    schema_version: Literal[1]
    name: str
    version: Version
    created_at: datetime
    etl: EtlInfo
    source: SourceInfo
    files: dict[str, FileEntry]


class FeatureSetStats(_Model):
    """Coverage of a feature set: images indexed, and version images it leaves out."""

    n_images: int
    n_missing: int


class FeatureSetManifest(_Model):
    """``manifest.json`` of a feature set; its sha256 pins the set."""

    schema_version: Literal[1]
    dataset: Pin
    family: str
    extractor: dict[str, Any]
    files: dict[str, FileEntry]
    stats: FeatureSetStats
    etl: EtlInfo
    created_at: datetime


class FeatureSetPin(_Model):
    """A data-config reference to one exact feature set: its dataset version, family and manifest."""

    dataset: Pin
    family: str
    manifest_sha256: str


def _check_dataset_pin(manifest: FeatureSetManifest, pin: Pin) -> None:
    """Raise ``PinMismatch`` unless the feature set was published for exactly ``pin``."""
    recorded = manifest.dataset.manifest_sha256
    if recorded != pin.manifest_sha256:
        raise PinMismatch(
            f"feature set {manifest.family!r} was published for dataset manifest {recorded}, "
            f"but the pin expects {pin.manifest_sha256}"
        )


def dump_manifest(manifest: _Model) -> bytes:
    """Serialise to JSON in field order, indented, with a trailing newline.

    The same model always yields the same bytes, so the sha256 of the published bytes is stable.
    """
    return (manifest.model_dump_json(indent=2) + "\n").encode("utf-8")


def manifest_sha256(data: bytes) -> str:
    """Return the hex sha256 of the exact manifest bytes."""
    return hashlib.sha256(data).hexdigest()
