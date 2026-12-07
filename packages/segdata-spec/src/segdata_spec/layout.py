"""S3 key layout and local cache paths shared by publish, sync and read."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from segdata_spec.resize import ResizeSpec

MANIFEST_NAME = "manifest.json"
# The provenance file of a pool part or label registry, written last.
INGEST_NAME = "ingest.json"
# The folder of a pool family that holds its label registries; never a valid group segment.
LABELS_DIR = "_labels"
EXTRACTOR_SPEC_NAME = "_extractor_spec.json"
FEATURE_INDEX_NAME = "index.parquet"
# The marker namespace of a tables-only sync, beside the resize ids.
TABLES_MARKER_ID = "tables"
# The marker namespace of feature-set syncs, beside the resize ids.
FEATURES_MARKER_ID = "features"
_RESERVED_MARKER_IDS = {TABLES_MARKER_ID, FEATURES_MARKER_ID}
_SEGMENT = re.compile(r"[a-z0-9][a-z0-9._-]*")
# A pool group keeps its source's case (Catlin regions, Benthos sites); no group starts with "_".
_GROUP_SEGMENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_IMAGE_STORE_PREFIX = re.compile(r"images/([^/]+)/")
FEATURE_EXTENSION = ".featurevector"
# The folder of a dataset version that holds its feature sets, one subfolder per family.
FEATURE_SETS_DIR = "features"


def dataset_prefix(name: str, version: str) -> str:
    """Return the key prefix of a dataset version, ending in ``/``."""
    return f"datasets/{name}/{version}/"


def taxonomy_prefix(name: str, version: str) -> str:
    """Return the key prefix of a taxonomy version, ending in ``/``."""
    return f"taxonomy/{name}/{version}/"


def pool_prefix(family: str) -> str:
    """Return ``pool/<family>/``, the key prefix of a family's parts and label registries.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
    """
    return f"pool/{check_segment(family, 'family')}/"


def pool_group_prefix(family: str, group: str) -> str:
    """Return ``pool/<family>/<group>/``, the key prefix of one group's parts.

    Raises:
        ValueError: ``family`` is not a lowercase key segment, or ``group`` not a group segment.
    """
    return f"{pool_prefix(family)}{check_group_segment(group)}/"


def pool_part_prefix(family: str, group: str, ingest_id: str) -> str:
    """Return ``pool/<family>/<group>/<ingest_id>/``, the key prefix of one part.

    Raises:
        ValueError: ``family`` is not a lowercase key segment, or ``group`` not a group segment.
    """
    return f"{pool_group_prefix(family, group)}{ingest_id}/"


def pool_labels_prefix(family: str, ingest_id: str) -> str:
    """Return ``pool/<family>/_labels/<ingest_id>/``, the key prefix of one label registry.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
    """
    return f"{pool_prefix(family)}{LABELS_DIR}/{ingest_id}/"


def image_prefix(dataset: str) -> str:
    """Return ``images/<dataset>/``, the key prefix of ``dataset``'s images.

    Raises:
        ValueError: ``dataset`` is not a lowercase key segment.
    """
    return f"images/{check_segment(dataset, 'image store')}/"


def check_segment(value: str, what: str) -> str:
    """Return ``value`` when it is a lowercase key segment (``[a-z0-9][a-z0-9._-]*``, no ``..``).

    Raises:
        ValueError: ``value`` is not a lowercase key segment; ``what`` names it in the message.
    """
    if not _SEGMENT.fullmatch(value) or ".." in value:
        raise ValueError(f"{what} {value!r} is not a valid key segment ([a-z0-9][a-z0-9._-]*)")
    return value


def check_group_segment(value: str) -> str:
    """Return ``value`` when it is a pool group segment (``[A-Za-z0-9][A-Za-z0-9._-]*``, no ``..``).

    Raises:
        ValueError: ``value`` is not a group segment; the message names it as a group.
    """
    if not _GROUP_SEGMENT.fullmatch(value) or ".." in value:
        raise ValueError(
            f"group {value!r} is not a valid group key segment ([A-Za-z0-9][A-Za-z0-9._-]*)"
        )
    return value


def image_store_segment(prefix: str) -> str:
    """Return the segment of an ``images/<segment>/`` prefix, the inverse of ``image_prefix``.

    Raises:
        ValueError: ``prefix`` is not exactly ``images/<segment>/``, or the segment is not a
            lowercase key segment.
    """
    match = _IMAGE_STORE_PREFIX.fullmatch(prefix)
    if match is None:
        raise ValueError(f"image store prefix {prefix!r} is not images/<segment>/")
    return check_segment(match.group(1), "image store segment")


def feature_store_prefix(store: str, family: str) -> str:
    """Return ``features/<store>/<family>/``, the write-once home of a family's feature files.

    Raises:
        ValueError: ``store`` or ``family`` is not a lowercase key segment.
    """
    return f"features/{check_segment(store, 'store')}/{check_segment(family, 'family')}/"


def feature_key(store: str, family: str, image_id: str, suffix: str | None = None) -> str:
    """Return the key of one image's feature file, ``<image_id>[~<suffix>].featurevector``.

    Raises:
        ValueError: ``store``, ``family`` or ``suffix`` is not a lowercase key segment.
    """
    stem = image_id if suffix is None else f"{image_id}~{check_segment(suffix, 'suffix')}"
    return f"{feature_store_prefix(store, family)}{stem}{FEATURE_EXTENSION}"


def feature_set_prefix(name: str, version: str, family: str) -> str:
    """Return ``datasets/<name>/<version>/features/<family>/``, a version's feature-set prefix.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
    """
    return f"{dataset_prefix(name, version)}{FEATURE_SETS_DIR}/{check_segment(family, 'family')}/"


def cache_path(cache_dir: Path, bucket: str, key: str) -> Path:
    """Return ``<cache_dir>/<bucket>/<key>``, refusing a bucket or key that would leave the cache."""
    if bucket in ("", ".", "..") or "/" in bucket:
        raise ValueError(f"refusing S3 bucket outside the cache layout: {bucket!r}")
    if key.startswith("/") or ".." in key.split("/"):
        raise ValueError(f"refusing S3 key outside the cache layout: {key!r}")
    return cache_dir / bucket / key


def resized_cache_path(cache_dir: Path, spec: ResizeSpec, bucket: str, key: str) -> Path:
    """Return ``<cache_dir>/resized/<spec.id>/<bucket>/<key>``, refusing keys that escape it."""
    return cache_path(cache_dir / "resized" / spec.id, bucket, key)


def resize_id(spec: ResizeSpec | None) -> str:
    """Return ``spec.id``, or ``original`` for images cached as is."""
    return "original" if spec is None else spec.id


def synced_marker_dir(cache_dir: Path, rid: str, bucket: str, dataset: str, version: str) -> Path:
    """Return ``<cache_dir>/synced/<rid>/<bucket>/<dataset>/<version>``, the sync marker directory."""
    return cache_path(cache_dir / "synced" / rid, bucket, f"{dataset}/{version}")


def synced_feature_marker_dir(
    cache_dir: Path, family: str, bucket: str, dataset: str, version: str
) -> Path:
    """Return ``<cache_dir>/synced/features/<family>/<bucket>/<dataset>/<version>``.

    Raises:
        ValueError: ``family`` is not a lowercase key segment.
    """
    root = cache_dir / "synced" / FEATURES_MARKER_ID / check_segment(family, "family")
    return cache_path(root, bucket, f"{dataset}/{version}")


def synced_resize_ids(cache_dir: Path, bucket: str, dataset: str, version: str) -> list[str]:
    """Return the sorted resize ids that have a sync marker for this dataset version.

    The tables-only and feature-set marker namespaces are not resize ids and are skipped.
    """
    root = cache_dir / "synced"
    if not root.is_dir():
        return []
    return sorted(
        child.name
        for child in root.iterdir()
        if child.name not in _RESERVED_MARKER_IDS
        and any(synced_marker_dir(cache_dir, child.name, bucket, dataset, version).glob("*.json"))
    )
