"""Schema of a SageMaker run YAML (sagemaker/runs/*.yaml).

A run YAML names the TrainingJob's resources (``job``) and the trainer run it executes
(``train``). Every key is required; unknown keys are errors.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, PositiveInt, ValidationError, field_validator


class JobConfig(BaseModel):
    """Resources of the SageMaker TrainingJob.

    Attributes:
        name_prefix: Prefix of the TrainingJob name.
        image: Training image, as ``repository:tag``.
        instance_type: SageMaker instance type, e.g. ``ml.g6e.8xlarge``.
        volume_gb: Size of the ML storage volume in GB. On an instance type with local NVMe
            storage (every ml.g6e type) the storage is the NVMe and its size is fixed, but
            SageMaker still refuses a value above that size or above the account's volume quota.
        max_runtime_hours: Hard limit on the job's runtime in hours.
        data_cache: ``s3://`` prefix, ending in ``/``, of a prebuilt data cache in the layout
            ``scripts/sync_data.py`` writes. The job gets it as the File-mode ``cache`` channel
            and checks it with ``scripts/check_cache.py`` in place of syncing. None syncs the
            cache in the job. The key is required.
    """

    model_config = ConfigDict(extra="forbid")

    name_prefix: str
    image: str
    instance_type: str
    volume_gb: PositiveInt
    max_runtime_hours: PositiveInt
    data_cache: str | None

    @field_validator("data_cache")
    @classmethod
    def _s3_prefix(cls, value: str | None) -> str | None:
        """Refuse a ``data_cache`` that is not an ``s3://bucket/prefix/`` URI."""
        if value is None:
            return value
        bucket, _, key = value.removeprefix("s3://").partition("/")
        segments = key.split("/")[:-1]
        valid = value.startswith("s3://") and value.endswith("/") and bucket and segments
        if not valid or not all(segments):
            raise ValueError(f"data_cache must be an s3://<bucket>/<prefix>/ URI; got {value!r}")
        return value


class TrainConfig(BaseModel):
    """The trainer run the job executes.

    Attributes:
        run_name: Trainer run name (``--run-name``).
        init_weights: Starting weights for a fresh run, relative to the source job's
            checkpoint prefix, or None to start from scratch. The key is required.
        args: Arguments passed through to ``scripts/train.py`` (the Slurm PIPELINE_ARGS).
    """

    model_config = ConfigDict(extra="forbid")

    run_name: str
    init_weights: str | None
    args: list[str]


class RunConfig(BaseModel):
    """A whole run YAML.

    Attributes:
        job: TrainingJob resources.
        train: Trainer run.
    """

    model_config = ConfigDict(extra="forbid")

    job: JobConfig
    train: TrainConfig


def load_run_config(path: str | Path) -> RunConfig:
    """Load and validate a run YAML.

    Args:
        path: Path of the run YAML.

    Returns:
        The validated run config.

    Raises:
        ValueError: If the file does not match the schema. The message starts with ``path``.
    """
    raw = yaml.safe_load(Path(path).read_text())
    try:
        return RunConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"{path}: {exc}") from exc
