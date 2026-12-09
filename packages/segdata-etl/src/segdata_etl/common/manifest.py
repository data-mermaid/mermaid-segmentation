"""The typed ``manifest.json`` that ``<name>_raw_ingest`` writes and the dataset builders read."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .release import RawBuild, S3Target, annotations_parquet_name


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, serialize_by_alias=True)


class IngestSource(_Model):
    """Provenance of an external dataset."""

    citation: str
    raw_data_url: str
    license: str


class IngestS3(_Model):
    """Where the ingested files live."""

    bucket: str
    prefix: str
    annotations_parquet: str
    image_key_template: str


class IngestSchema(_Model):
    """Column descriptions of the annotations parquet."""

    parquet_columns: dict[str, str]


class Ingestion(_Model):
    """What the ingest did: drop counts, upload count, and dataset-specific details."""

    dropped: dict[str, int]
    images_uploaded: int
    details: dict[str, Any] = Field(default_factory=dict)


class IngestManifest(_Model):
    """The ``manifest.json`` of one ingested dataset prefix."""

    dataset_name: str
    source: IngestSource
    created_at_utc: str
    s3: IngestS3
    # ``schema`` would shadow ``BaseModel.schema``; the JSON key stays ``schema``.
    parquet_schema: IngestSchema = Field(alias="schema")
    ingestion: Ingestion


def build_manifest(
    dataset_name: str,
    source: IngestSource,
    target: S3Target,
    *,
    image_key_template: str,
    parquet_columns: dict[str, str],
    dropped: dict[str, int],
    images_uploaded: int,
    details: dict[str, Any],
) -> IngestManifest:
    """Return the ``manifest.json`` content describing an ingested dataset."""
    return IngestManifest(
        dataset_name=dataset_name,
        source=source,
        created_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
        s3=IngestS3(
            bucket=target.bucket,
            prefix=target.prefix,
            annotations_parquet=f"{target.prefix}/{annotations_parquet_name(dataset_name)}",
            image_key_template=image_key_template,
        ),
        schema=IngestSchema(parquet_columns=parquet_columns),
        ingestion=Ingestion(dropped=dropped, images_uploaded=images_uploaded, details=details),
    )


@dataclass(frozen=True)
class RawIngestSpec:
    """One raw dataset's ingest: what it publishes, and its read, build and details steps.

    ``image_key_template`` is relative to the target prefix. ``read(data_dir, workers)`` reads
    the raw tree, taking each param of ``read_params`` by keyword too; ``build(raw)`` turns it into
    a ``RawBuild``, and
    ``details(build, uploaded, prefix)`` returns the manifest's ``ingestion.details``, where
    ``uploaded`` holds the files each upload group sent. A group in ``refreshed_on_overwrite`` is
    uploaded again under ``overwrite``.
    """

    name: str
    source: IngestSource
    parquet_columns: dict[str, str]
    sort_keys: list[str]
    image_key_template: str
    read: Callable[..., Any]
    build: Callable[[Any], RawBuild]
    details: Callable[[RawBuild, dict[str, int], str], dict[str, Any]]
    refreshed_on_overwrite: frozenset[str] = frozenset()
    read_params: tuple[str, ...] = ()


def raw_manifest(
    spec: RawIngestSpec, build: RawBuild, target: S3Target, uploaded: dict[str, int]
) -> IngestManifest:
    """Return the ``manifest.json`` of ``spec``'s dataset published to ``target``."""
    return build_manifest(
        spec.name,
        spec.source,
        target,
        image_key_template=f"{target.prefix}/{spec.image_key_template}",
        parquet_columns=spec.parquet_columns,
        dropped=build.dropped,
        images_uploaded=uploaded["images"],
        details=spec.details(build, uploaded, target.prefix),
    )
