"""Selection configs: which pool parts and label registry a dataset version is resolved from.

A selection is a committed YAML file. Policy ``latest`` takes each group's newest published part;
policy ``pinned`` takes exactly the ingests it names. Label mode ``identity`` keeps the registry's
labels; ``mapped`` maps them by a committed label-mapping snapshot onto a pinned taxonomy.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, Self

from botocore.exceptions import ClientError
from pydantic import BaseModel, ConfigDict, model_validator

from segdata_etl.datasets.coralnet.known_exclusions import excluded_groups
from segdata_etl.pool.stage import latest_ingests, published_ingests
from segdata_spec import DATASET_BUCKET
from segdata_spec import git as spec_git
from segdata_spec.errors import ManifestNotFound, PinMismatch, PublishRefused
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


class SelectionCurate(_Config):
    """Repo-relative paths of the curation inputs a mapped selection applies."""

    overrides: str
    blacklist: str


class SelectionLabelMapping(_Config):
    """The repo-relative path of a label-mapping snapshot and the sha256 of its bytes."""

    path: str
    sha256: str


class SelectionConfig(_Config):
    """A committed selection: the dataset it builds and the pool ingests it resolves from."""

    dataset: str
    family: str
    kind: Literal["points", "dense"]
    policy: Literal["latest", "pinned"]
    pinned: dict[str, str] = {}
    labels_ingest: str | None = None
    taxonomy: Pin | None = None
    label_mode: Literal["identity", "mapped"]
    exclusions: str | None = None
    curate: SelectionCurate | None = None
    label_mapping: SelectionLabelMapping | None = None
    source: SelectionSource

    @model_validator(mode="after")
    def _pinned_names_labels(self) -> Self:
        """Require ``labels_ingest`` under policy ``pinned``, and no ``pinned`` under ``latest``."""
        if self.policy == "pinned" and self.labels_ingest is None:
            raise ValueError("a pinned selection requires labels_ingest")
        if self.policy == "latest" and self.pinned:
            raise ValueError("a latest selection cannot pin ingests")
        return self

    @model_validator(mode="after")
    def _label_mode_inputs(self) -> Self:
        """Require ``label_mapping`` and ``taxonomy`` when mapped; refuse mapped-only keys else."""
        if self.label_mode == "mapped":
            if self.label_mapping is None:
                raise ValueError("a mapped selection requires label_mapping")
            if self.taxonomy is None:
                raise ValueError("a mapped selection requires taxonomy")
            return self
        if self.curate is not None:
            raise ValueError("curate applies to mapped selections only")
        if self.label_mapping is not None:
            raise ValueError("an identity selection cannot name a label_mapping")
        return self


def _named_files(cfg: SelectionConfig) -> list[str]:
    """Return the repo-relative paths of every file ``cfg`` names."""
    paths = [cfg.exclusions]
    if cfg.curate is not None:
        paths += [cfg.curate.overrides, cfg.curate.blacklist]
    if cfg.label_mapping is not None:
        paths.append(cfg.label_mapping.path)
    return [p for p in paths if p is not None]


def read_named_files(root: Path, cfg: SelectionConfig) -> dict[str, bytes]:
    """Return the bytes of each file ``cfg`` names, by its repo-relative path.

    Raises:
        PublishRefused: A named file is not a tracked file of the repo.
    """
    files: dict[str, bytes] = {}
    for name in _named_files(cfg):
        if not spec_git.is_tracked(root, root / name):
            raise PublishRefused(f"selection input {name} is not committed in {root}")
        files[name] = (root / name).read_bytes()
    return files


def selection_record(
    root: Path, git: spec_git.GitState, path: Path, data: bytes, cfg: SelectionConfig
) -> Selection:
    """Return the manifest record of the selection file at ``path``, whose bytes are ``data``.

    ``path`` is recorded relative to the repo ``root``, with HEAD and a sha256 over the selection
    and every file ``cfg`` names: of the sorted lines ``<path>:<sha256>``, one per file.

    Raises:
        PublishRefused: The tree has uncommitted tracked changes, or ``path`` or a named file is
            not a tracked file of the repo.
        PinMismatch: The label-mapping snapshot's bytes differ from its recorded sha256.
    """
    if git.dirty:
        raise PublishRefused("working tree has uncommitted changes to tracked files")
    if not spec_git.is_tracked(root, path):
        raise PublishRefused(f"selection {path} is not committed in {root}")
    relative = path.absolute().relative_to(root.absolute()).as_posix()
    return record_selection(git.sha, relative, data, read_named_files(root, cfg), cfg)


def record_selection(
    git_sha: str, path: str, data: bytes, files: Mapping[str, bytes], cfg: SelectionConfig
) -> Selection:
    """Return the manifest record of the selection at repo-relative ``path``, read at ``git_sha``.

    ``data`` is the selection's bytes and ``files`` the bytes of every file ``cfg`` names, by
    repo-relative path. The sha256 is over the sorted lines ``<path>:<sha256>``, one per file.

    Raises:
        PinMismatch: The label-mapping snapshot's bytes differ from its recorded sha256.
    """
    mapping = cfg.label_mapping
    if mapping is not None and hashlib.sha256(files[mapping.path]).hexdigest() != mapping.sha256:
        raise PinMismatch(f"label mapping {mapping.path} does not match its sha256")
    return Selection(
        path=path,
        git_sha=git_sha,
        sha256=hashlib.sha256(
            "".join(
                sorted(
                    f"{name}:{hashlib.sha256(blob).hexdigest()}\n"
                    for name, blob in {**files, path: data}.items()
                )
            ).encode()
        ).hexdigest(),
        policy=cfg.policy,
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


def _excluded_groups(root: Path, cfg: SelectionConfig) -> set[str]:
    """Return the groups ``cfg``'s exclusions file leaves out.

    Raises:
        ValueError: ``cfg`` names an exclusions file and its family is not ``coralnet``, or the
            file is malformed.
    """
    if cfg.exclusions is None:
        return set()
    if cfg.family != "coralnet":
        raise ValueError(f"family {cfg.family!r} reads no exclusions file; got {cfg.exclusions}")
    return excluded_groups(root / cfg.exclusions)


def resolve_selection(cfg: SelectionConfig, client: Any, root: Path) -> list[IngestRef]:
    """Return the refs of the published parts ``cfg`` selects, sorted by group.

    With an exclusions file, read relative to the repo ``root``, the groups
    it names are left out; for CoralNet those are its ``rejected`` and ``content_error`` sources
    and its other kinds keep their latest ingest.

    Raises:
        ManifestNotFound: A pinned ingest is not published.
        ValueError: The family is not a lowercase key segment or a pinned group not a group
            segment, the exclusions file is malformed, or a pinned group is excluded.
    """
    return resolve_refs(cfg, client, _excluded_groups(root, cfg))


def resolve_refs(cfg: SelectionConfig, client: Any, excluded: set[str]) -> list[IngestRef]:
    """Return the refs of the published parts ``cfg`` selects, less the ``excluded`` groups.

    The refs are sorted by group.

    Raises:
        ManifestNotFound: A pinned ingest is not published.
        ValueError: The family is not a lowercase key segment or a pinned group not a group
            segment, or a pinned group is excluded.
    """
    if cfg.policy == "latest":
        refs = latest_ingests(client, DATASET_BUCKET, cfg.family)
        return [ref for ref in refs if ref.group not in excluded]
    if pinned_excluded := sorted(excluded & set(cfg.pinned)):
        raise ValueError(f"pinned groups {pinned_excluded} are excluded by {cfg.exclusions}")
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
    _, registries = published_ingests(client, DATASET_BUCKET, cfg.family)
    if not registries:
        raise ManifestNotFound(f"pool family {cfg.family!r} has no published label registry")
    registry, sha = max(registries, key=lambda item: item[0].created_at)
    return registry.ingest_id, sha
