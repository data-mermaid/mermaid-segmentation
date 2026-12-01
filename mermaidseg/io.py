"""Configuration loading, merging, and command-line overrides for training runs."""

import argparse
from collections.abc import Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast, overload

import albumentations as A
import yaml

from mermaidseg.config import (
    REPO_ROOT as REPO_ROOT,
)
from mermaidseg.config import (
    LoggerConfig,
    ModelConfig,
    RunConfig,
    TrainingConfig,
    lookup_class,
    validate_section,
)
from mermaidseg.config import (
    resolve_repo_path as resolve_repo_path,
)
from mermaidseg.data.config import DataSection
from mermaidseg.inference.preprocess import CV2_INTERPOLATION, IMAGENET_MEAN, IMAGENET_STD


def _read_mapping(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open(encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}
    if not isinstance(loaded, Mapping):
        raise ValueError(
            f"Configuration file {config_path} must contain a mapping at the top level."
        )
    return dict(loaded)


@overload
def load_section(config_path: str | Path, section: Literal["data"]) -> DataSection: ...
@overload
def load_section(config_path: str | Path, section: Literal["model"]) -> ModelConfig: ...
@overload
def load_section(config_path: str | Path, section: Literal["training"]) -> TrainingConfig: ...
@overload
def load_section(config_path: str | Path, section: Literal["logger"]) -> LoggerConfig: ...
def load_section(
    config_path: str | Path, section: Literal["data", "model", "training", "logger"]
) -> DataSection | ModelConfig | TrainingConfig | LoggerConfig:
    """Load one config section from a YAML file wrapped in its section key, and validate it.

    Returns the section's model from ``mermaidseg.config``.

    Raises:
        ValueError: If the file's only top-level key is not ``section``, the section sets a key
            the run sets at run time, or the section does not match its schema. The message
            names the file.
    """
    return validate_section(_read_mapping(config_path), section, config_path)


def build_train_parser() -> argparse.ArgumentParser:
    """Build the argument parser of ``scripts/train.py``."""
    # CLI overrides used by the slurm/launch_*.sh experiment launchers.
    parser = argparse.ArgumentParser(description="Semantic Segmentation Run", allow_abbrev=False)
    parser.add_argument("--run-name", type=str)
    parser.add_argument("--batch-size", type=int, help="batch size")
    parser.add_argument(
        "--training-config",
        default="configs/training_config_cbm_final.yaml",
        help="path to the training config YAML",
    )
    parser.add_argument(
        "--model-config",
        default="configs/model_config_cbm_dpt_lora_vitl.yaml",
        help="path to the model config YAML (default: rank-16 ViT-L LoRA)",
    )
    parser.add_argument(
        "--data-config",
        default="configs/data_config.yaml",
        help="path to the data config YAML (default: the final-run mixture of pinned versions)",
    )
    parser.add_argument(
        "--logger-config",
        default="configs/logger_config.yaml",
        help="path to the logger config YAML",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=256,
        help="square train crop and val resize in pixels; also sets model.input_size",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        required=True,
        help="DataLoader workers per process (per rank under torchrun); must be >= 1",
    )
    parser.add_argument(
        "--nccl-timeout-min",
        type=float,
        default=30.0,
        help="minutes a collective may wait for a slow rank before the job is killed (> 0)",
    )
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        help="microbatches per optimizer step (default: training config, usually 1)",
    )
    parser.add_argument(
        "--preempt-checkpoint-every-steps",
        type=int,
        default=0,
        help=(
            "Also write one rolling model_preempt{step} checkpoint every N optimizer "
            "updates (0 disables). model_step interval checkpoints are unchanged."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="root for run outputs; checkpoints land in <output-dir>/model_checkpoints/<run>",
    )
    parser.add_argument(
        "--cache-dir",
        required=True,
        help="dataset cache root that scripts/sync_data.py filled from the data config's pins",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="path to a checkpoint to resume from",
    )
    parser.add_argument(
        "--init-weights",
        default=None,
        help=(
            "path to a checkpoint whose model weights initialize a new run. The "
            "optimizer and warmup schedule stay as just constructed. Mutually "
            "exclusive with --checkpoint"
        ),
    )
    parser.set_defaults(run_name="mermaid_base_run_dinov3_lora_dpt_all")
    return parser


def check_train_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Reject trainer arguments that parse but cannot run, through ``parser.error``."""
    if args.preempt_checkpoint_every_steps < 0:
        parser.error("--preempt-checkpoint-every-steps must be >= 0")
    if args.num_workers < 1:
        parser.error("--num-workers must be >= 1")
    if args.nccl_timeout_min <= 0:
        parser.error("--nccl-timeout-min must be > 0")
    if args.checkpoint is not None and args.init_weights is not None:
        parser.error("pass only one of --checkpoint and --init-weights")


def update_config_with_args(config: RunConfig, args: argparse.Namespace) -> RunConfig:
    """Update configuration with the command-line overrides that are given."""
    if args.run_name is not None:
        config.run_name = args.run_name
    if args.batch_size is not None:
        config.training.batch_size = args.batch_size
    return config


AUGMENTATION_CLASSES: dict[str, type[A.BasicTransform]] = {
    "SmallestMaxSize": A.SmallestMaxSize,
    "RandomResizedCrop": A.RandomResizedCrop,
    "HorizontalFlip": A.HorizontalFlip,
    "VerticalFlip": A.VerticalFlip,
    "ColorJitter": A.ColorJitter,
}


def _normalize() -> A.Normalize:
    return A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)


def compile_transform(spec: Mapping[str, Mapping[str, Any]]) -> A.Compose:
    """Compile a train split's ``transform`` spec (augmentation name -> kwargs) into a ``Compose``.

    ``Normalize`` with the ImageNet statistics is always appended last; a spec cannot set it.

    Raises:
        ValueError: If a name is not in :data:`AUGMENTATION_CLASSES`.
    """
    transforms = [
        lookup_class(AUGMENTATION_CLASSES, "augmentation", name)(**params)
        for name, params in spec.items()
    ]
    return A.Compose([*transforms, _normalize()])


def build_eval_transform(input_size: Sequence[int]) -> A.Compose:
    """Return the val/test transform: ``Resize`` to ``input_size`` (height, width), then Normalize."""
    height, width = int(input_size[0]), int(input_size[1])
    return A.Compose(
        [A.Resize(height=height, width=width, interpolation=CV2_INTERPOLATION, p=1), _normalize()]
    )


def apply_resolution(spec: Any, resolution: int) -> Any:
    """Set every ``RandomResizedCrop`` size in a raw spec.

    Walks the YAML mapping in place. Every other transform is left unchanged; val/test sizes
    come from ``model.input_size``.
    """
    if isinstance(spec, Mapping):
        for key, value in spec.items():
            if key == "RandomResizedCrop" and isinstance(value, Mapping):
                cast("MutableMapping[str, Any]", value)["size"] = [resolution, resolution]
            else:
                apply_resolution(value, resolution)
    elif isinstance(spec, list):
        for item in spec:
            apply_resolution(item, resolution)
    return spec


def _apply_data_resolution(data: DataSection, resolution: int) -> None:
    """Set every ``RandomResizedCrop`` size in the train transforms of ``data``, in place."""
    transforms = [e.train.transform for e in data.datasets.values() if e.train is not None]
    if data.default is not None and data.default.train is not None:
        transforms.append(data.default.train.transform)
    for transform in transforms:
        if transform is not None:
            apply_resolution(transform, resolution)


def setup_config(
    config_path_dict: Mapping[str, str | Path], resolution: int | None = None
) -> RunConfig:
    """Load the four section files of a run into one :class:`mermaidseg.config.RunConfig`.

    Takes a mapping of section name -> YAML path::

        {"data": "configs/data_config.yaml",
         "model": "configs/model_config_cbm_dpt_lora_vitl.yaml",
         "training": "configs/training_config_cbm_final.yaml",
         "logger": "configs/logger_config.yaml"}

    Each file wraps its contents in its section key and is validated against that section's
    schema (:func:`load_section`).

    ``resolution`` sets the square train crop (:func:`apply_resolution`) and ``model.input_size``,
    which sizes the val/test resize (:func:`build_eval_transform`).

    Raises:
        ValueError: If a section's path is missing from ``config_path_dict``, or a file is
            unwrapped or does not match its schema.
    """
    sections = ("data", "model", "training", "logger")
    missing = [name for name in sections if name not in config_path_dict]
    if missing:
        raise ValueError(f"config paths are missing the sections: {', '.join(missing)}")
    data = load_section(config_path_dict["data"], "data")
    model = load_section(config_path_dict["model"], "model")
    if resolution is not None:
        _apply_data_resolution(data, int(resolution))
        model.input_size = [int(resolution), int(resolution)]
    return RunConfig(
        data=data,
        model=model,
        training=load_section(config_path_dict["training"], "training"),
        logger=load_section(config_path_dict["logger"], "logger"),
    )
