"""Selection configs: which pool parts and label registry a dataset version is resolved from.

A selection is a committed YAML file. Policy ``latest`` takes each group's newest published part;
policy ``pinned`` takes exactly the ingests it names.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from botocore.exceptions import ClientError
from pydantic import BaseModel, ConfigDict, model_validator

from segdata_etl.pool.stage import latest_ingests, latest_registry
from segdata_spec import DATASET_BUCKET
from segdata_spec import git as spec_git
from segdata_spec.errors import ManifestNotFound, PublishRefused
from segdata_spec.layout import INGEST_NAME, pool_labels_prefix, pool_part_prefix
from segdata_spec.manifest import IngestRef, Pin, Selection, manifest_sha256
from segdata_spec.s3 import get_bytes, is_not_found


class _Config(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SelectionSource(_Config):
    """The source fields a version resolved by the selection records besides its pool URI."""

    type: str
    citation: str | None = None
    license: str | None = None


class SelectionConfig(_Config):
    """A committed selection: the dataset it builds and the pool ingests it resolves from."""

    dataset: str
    family: str
    kind: Literal["points", "dense"]
    policy: Literal["latest", "pinned"]
    pinned: dict[str, str] = {}
    labels_ingest: str | None = None
    taxonomy: Pin | None = None
    label_mode: Literal["identity"]
    source: SelectionSource

    @model_validator(mode="after")
    def _pinned_names_labels(self) -> Self:
        """Require ``labels_ingest`` under policy ``pinned``, and no ``pinned`` under ``latest``."""
        if self.policy == "pinned" and self.labels_ingest is None:
            raise ValueError("a pinned selection requires labels_ingest")
        if self.policy == "latest" and self.pinned:
            raise ValueError("a latest selection cannot pin ingests")
        return self


def parse_selection(data: bytes) -> SelectionConfig:
    """Parse selection YAML bytes.

    Raises:
        yaml.YAMLError: ``data`` is not YAML.
        pydantic.ValidationError: A key is unknown or missing, or a value is invalid.
    """
    return SelectionConfig.model_validate(yaml.safe_load(data))


def dump_selection(config: SelectionConfig) -> str:
    """Return ``config`` as YAML in field order, the form ``parse_selection`` reads back."""
    data: dict[str, Any] = config.model_dump(mode="json")
    return yaml.safe_dump(data, sort_keys=False)


def selection_record(
    root: Path, git: spec_git.GitState, path: Path, data: bytes, policy: Literal["latest", "pinned"]
) -> Selection:
    """Return the manifest record of the selection file at ``path``, whose bytes are ``data``.

    ``path`` is recorded relative to the repo ``root``, with HEAD and the sha256 of ``data``.

    Raises:
        PublishRefused: The tree has uncommitted tracked changes, or ``path`` is not a tracked file
            of the repo.
    """
    if git.dirty:
        raise PublishRefused("working tree has uncommitted changes to tracked files")
    if not spec_git.is_tracked(root, path):
        raise PublishRefused(f"selection {path} is not committed in {root}")
    relative = path.absolute().relative_to(root.absolute()).as_posix()
    return Selection(
        path=relative, git_sha=git.sha, sha256=hashlib.sha256(data).hexdigest(), policy=policy
    )


def _ingest_sha256(client: Any, key: str) -> str:
    """Return the sha256 of the published ``ingest.json`` at ``key``.

    Raises:
        ManifestNotFound: ``key`` is not published.
    """
    try:
        return manifest_sha256(get_bytes(client, DATASET_BUCKET, key))
    except ClientError as exc:
        if is_not_found(exc):
            raise ManifestNotFound(f"s3://{DATASET_BUCKET}/{key}") from exc
        raise


def resolve_selection(cfg: SelectionConfig, client: Any) -> list[IngestRef]:
    """Return the refs of the published parts ``cfg`` selects, sorted by group.

    Raises:
        ManifestNotFound: A pinned ingest is not published.
        ValueError: The family or a pinned group is not a lowercase key segment.
    """
    if cfg.policy == "latest":
        return latest_ingests(client, DATASET_BUCKET, cfg.family)
    return [
        IngestRef(
            group=group,
            ingest_id=ingest,
            sha256=_ingest_sha256(
                client, pool_part_prefix(cfg.family, group, ingest) + INGEST_NAME
            ),
        )
        for group, ingest in sorted(cfg.pinned.items())
    ]


def resolve_labels_ingest(cfg: SelectionConfig, client: Any) -> tuple[str, str]:
    """Return the ingest_id and ``ingest.json`` sha256 of the label registry ``cfg`` selects.

    A selection that names no ``labels_ingest`` takes the newest published registry.

    Raises:
        ManifestNotFound: The named registry is not published, or the family has none.
        ValueError: The family is not a lowercase key segment.
    """
    if cfg.labels_ingest is not None:
        key = pool_labels_prefix(cfg.family, cfg.labels_ingest) + INGEST_NAME
        return cfg.labels_ingest, _ingest_sha256(client, key)
    latest = latest_registry(client, DATASET_BUCKET, cfg.family)
    if latest is None:
        raise ManifestNotFound(f"pool family {cfg.family!r} has no published label registry")
    return latest
