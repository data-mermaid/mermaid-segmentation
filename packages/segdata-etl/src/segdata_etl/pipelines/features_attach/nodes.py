"""Pure nodes of the feature set attach: every decision, and no read or write."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from segdata_etl.catalog_datasets import AttachPlan, PinnedTables
from segdata_etl.common.featurevector import GatheredFeatures
from segdata_etl.io_nodes import StoredExtractor
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.features import extractor_key, refuse_other_identity
from segdata_spec.git import Publishable
from segdata_spec.layout import MANIFEST_NAME, cache_path, feature_set_prefix
from segdata_spec.manifest import ImageStore, Pin
from segdata_spec.read import VersionTables


def check_inputs(
    repo: Publishable, version: PinnedTables, family: str | None, allow_missing: Any
) -> tuple[Publishable, str, Pin, VersionTables, ImageStore, bool]:
    """Pass ``repo`` through, with the family, pin, tables, image store and checked ``allow_missing``.

    Kedro loads the inputs in order, so an unpublishable tree is refused before the version is
    synced. Every later node takes these outputs.

    Raises:
        ValueError: The ``feature_family`` param is not given, ``allow_missing`` is not a bool, or
            the version has no points.
    """
    # OmegaConf reads a YAML boolean (true, false, yes, off, ...) as a bool; any other value arrives as a string.
    if not isinstance(allow_missing, bool):
        raise ValueError(
            f"allow_missing must be a YAML boolean such as true or false, not {allow_missing!r}"
        )
    if family is None:
        raise ValueError(
            "features_attach needs `feature_family`; set its runtime param with kedro run "
            "--params (see conf/base/parameters.yml)"
        )
    pin, tables = version.pin, version.version
    if tables.points is None:
        raise ValueError(f"{pin.name} {pin.version} has no points.parquet to check coverage on")
    return repo, family, pin, tables, tables.manifest.image_store, allow_missing


def refuse_existing_set(
    published: bool, staged: bool, pin: Pin, family: str, stage_dir: str | None
) -> str:
    """Return ``family``, refused when its set of ``pin`` is already published, then staged.

    Raises:
        PublishRefused: The feature set is already published, or already staged.
    """
    if published:
        raise PublishRefused(
            f"feature set {family} of {pin.name} {pin.version} is already published in "
            f"{DATASET_BUCKET}"
        )
    if staged:
        # feature_set_state refuses a null stage_dir before it can report a staged set.
        assert stage_dir is not None
        set_dir = cache_path(
            Path(stage_dir), DATASET_BUCKET, feature_set_prefix(pin.name, pin.version, family)
        )
        raise PublishRefused(f"{set_dir / MANIFEST_NAME} is already staged")
    return family


def refuse_other_extractor(
    stored: StoredExtractor, extractor: dict[str, Any], image_store: ImageStore, family: str
) -> dict[str, Any]:
    """Return ``extractor``, refused when the family's stored spec names another identity.

    A family with no stored spec takes any extractor; promote claims it.

    Raises:
        ExtractorMismatch: The stored spec names another identity.
    """
    if stored.spec is not None:
        key = extractor_key(image_store, DATASET_BUCKET, family)
        refuse_other_identity(stored.spec, extractor, f"s3://{DATASET_BUCKET}/{key}")
    return extractor


def attach_plan(
    *,
    gathered: GatheredFeatures,
    pin: Pin,
    family: str,
    extractor: dict[str, Any],
    allow_missing: bool,
    run_command: str,
    repo: Publishable,
) -> AttachPlan:
    """Plan the staging of the gathered vectors as feature set ``family`` of ``pin``."""
    return AttachPlan(
        gathered=gathered,
        pin=pin,
        family=family,
        extractor=extractor,
        allow_missing=allow_missing,
        command=run_command,
        repo=repo,
    )
