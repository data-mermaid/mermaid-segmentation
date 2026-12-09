"""Pure nodes of the raw ingests: the params, the upload plan and the release, and no read or write."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from segdata_etl.catalog_datasets import RawIngestRun, RawRelease
from segdata_etl.common.manifest import RawIngestSpec, raw_manifest
from segdata_etl.common.release import RawBuild, S3Target, UploadBatch, plan_uploads


def _checked_bool(name: str, value: Any) -> bool:
    # OmegaConf reads a YAML boolean (true, false, yes, off, ...) as a bool; any other value arrives as a string.
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a YAML boolean such as true or false, not {value!r}")
    return value


def check_inputs(data_dir: Any, overwrite: Any, skip_existing: Any, workers: int) -> RawIngestRun:
    """Check the run's params.

    Raises:
        ValueError: ``data_dir`` is null or not an absolute path, or ``overwrite`` or
            ``skip_existing`` is not a bool.
    """
    if not isinstance(data_dir, str) or not Path(data_dir).is_absolute():
        raise ValueError(
            "a raw ingest needs `data_dir`, the raw tree as an absolute path, as in "
            f"--params=data_dir=/abs/path, got {data_dir!r}"
        )
    return RawIngestRun(
        data_dir=Path(data_dir),
        overwrite=_checked_bool("overwrite", overwrite),
        skip_existing=_checked_bool("skip_existing", skip_existing),
        workers=workers,
    )


def upload_plan(
    spec: RawIngestSpec, build: RawBuild, target: S3Target, run: RawIngestRun
) -> list[UploadBatch]:
    """Plan the upload of each of ``build``'s upload groups under the target prefix."""
    return plan_uploads(
        build,
        target.prefix,
        skip_existing=run.skip_existing,
        overwrite=run.overwrite,
        refreshed_on_overwrite=spec.refreshed_on_overwrite,
    )


def release(
    spec: RawIngestSpec,
    build: RawBuild,
    uploaded: dict[str, int],
    target: S3Target,
    run: RawIngestRun,
) -> RawRelease:
    """Assemble the release, its manifest counting the files each upload group sent."""
    return RawRelease(
        target=target,
        dataset_name=spec.name,
        annotations=build.annotations,
        sort_by=spec.sort_keys,
        classes=build.classes,
        colors=build.colors,
        manifest=raw_manifest(spec, build, target, uploaded),
        overwrite=run.overwrite,
    )
