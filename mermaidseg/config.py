"""Schema of the YAML config sections: every key is required and an unknown key raises."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar, overload

from pydantic import BaseModel, ConfigDict, Field, RootModel, ValidationError

from mermaidseg.data.config import DataSection

_T = TypeVar("_T")

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_repo_path(path: str | Path) -> Path:
    """An absolute path as given; a relative path resolved against the repository root.

    The current directory never matters, so entrypoints run from anywhere.
    """
    path = Path(path)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def lookup_class(classes: Mapping[str, _T], kind: str, name: str) -> _T:
    """The entry of ``classes`` that a config names.

    Args:
        classes: Allowlist from config name to class.
        kind: What the name refers to, for the error message (``"model"``, ``"loss"``).
        name: The name from the config.

    Raises:
        ValueError: If ``name`` is not in ``classes``.
    """
    if name not in classes:
        raise ValueError(f"unknown {kind} {name!r}; expected one of {sorted(classes)}")
    return classes[name]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LossConfig(_Strict):
    """``training.loss``."""

    type: Literal["ConceptBottleneckLoss"]
    lambda_weight: float
    ignore_index: int
    per_pixel_loss_weight: float
    per_image_loss_weight: float
    taxonomic_logit_l2_weight: float = Field(default=0.0, ge=0, allow_inf_nan=False)


class TaxonomicLossConfig(_Strict):
    """``training.taxonomic_loss``."""

    ambiguity_policy: Literal["permissive"]
    kl_weight: float
    kl_stop_grad_coarse: bool
    rank_relu_weight: float = Field(default=0.0, ge=0, allow_inf_nan=False)


class OptimizerConfig(_Strict):
    """``training.optimizer``."""

    type: Literal["AdamW"]
    weight_decay: float
    lora_lr: float
    dpt_lr: float


class SchedulerConfig(_Strict):
    """``training.scheduler``."""

    type: Literal["LinearLR"]
    start_factor: float
    end_factor: float
    total_iters: int
    step_every: Literal["iteration"]
    warmup_iters: int
    warmup_start_factor: float


class LoaderConfig(_Strict):
    """``training.loader``."""

    prefetch_factor: int
    val_prefetch_factor: int


_PatchSide = Annotated[int, Field(strict=True, gt=0, multiple_of=16)]
_PerRank = Annotated[int, Field(strict=True, gt=0)]


class MultiResolutionConfig(_Strict):
    """Uniformly sampled (height, width, images per rank) triples for training."""

    presets: list[tuple[_PatchSide, _PatchSide, _PerRank]] = Field(min_length=1)


class TrainingConfig(_Strict):
    """The ``training`` section."""

    detach_concepts: bool
    concept_mapping_path: str
    concept_removal: str
    concept_source_mask: str
    loss: LossConfig
    taxonomic_loss: TaxonomicLossConfig
    epochs: int
    max_grad_norm: float
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    mixed_precision: bool
    mixed_precision_dtype: Literal["bfloat16"]
    iterations_per_val_epoch: int
    iterations_per_train_epoch: int
    batch_size: int
    multi_resolution: MultiResolutionConfig | None = None
    seed: int
    loader: LoaderConfig
    stall_dump_sec: int
    world_size: int
    grad_accum_steps: int
    train_metrics_every: int
    checkpoint_every_steps: Annotated[int, Field(gt=0)]
    class_subset: list[str]
    padding: int
    label_roll_up: bool
    label_space: str
    # Set at run time from torchrun; a config file never sets it (see validate_section).
    distributed: bool | None = None

    def concept_mapping_file(self) -> Path:
        """``concept_mapping_path`` resolved against the repository root."""
        return resolve_repo_path(self.concept_mapping_path)


class ModelConfig(_Strict):
    """The ``model`` section."""

    name: Literal["ConceptBottleneckDPTLoRADINOv3"]
    encoder_name: str
    input_size: list[int]
    concept_feature_dim: int
    out_indices: list[int] | None
    neck_hidden_sizes: list[int]
    fusion_hidden_size: int
    # Integer factors stay ints: an upsampling factor becomes a ConvTranspose2d kernel size.
    reassemble_factors: list[int | float]
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    lora_target_modules: list[str]
    lora_bias: str


class WandbLoggerConfig(_Strict):
    """The ``logger`` section for ``tracker: wandb``."""

    tracker: Literal["wandb"]
    wandb_project: str
    wandb_entity: str | None
    train_log_interval: int


class MlflowLoggerConfig(_Strict):
    """The ``logger`` section for ``tracker: mlflow``."""

    tracker: Literal["mlflow"]
    experiment_name: str
    train_log_interval: int


class LoggerConfig(
    RootModel[Annotated[WandbLoggerConfig | MlflowLoggerConfig, Field(discriminator="tracker")]]
):
    """The ``logger`` section: the keys of the backend that ``tracker`` names."""


class RunConfig(_Strict):
    """A run's resolved config: the four sections, plus the run name the command line sets."""

    data: DataSection
    model: ModelConfig
    training: TrainingConfig
    logger: LoggerConfig
    # Set from --run-name, which build_train_parser defaults; a config file never sets it.
    run_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """The config as plain data, the form of ``config.yaml``, checkpoints and ``model.json``.

        Keys a file leaves out of an optional block stay absent; paths are strings.
        """
        return self.model_dump(mode="json", exclude_unset=True)


SECTION_MODELS: dict[str, type[BaseModel]] = {
    "data": DataSection,
    "model": ModelConfig,
    "training": TrainingConfig,
    "logger": LoggerConfig,
}


# Keys the run sets at run time, which a config file must not set.
_RUN_TIME_KEYS: dict[str, tuple[str, ...]] = {"training": ("distributed",)}


@overload
def validate_section(
    raw: Mapping[str, Any], section: Literal["data"], source: str | Path
) -> DataSection: ...
@overload
def validate_section(
    raw: Mapping[str, Any], section: Literal["model"], source: str | Path
) -> ModelConfig: ...
@overload
def validate_section(
    raw: Mapping[str, Any], section: Literal["training"], source: str | Path
) -> TrainingConfig: ...
@overload
def validate_section(
    raw: Mapping[str, Any], section: Literal["logger"], source: str | Path
) -> LoggerConfig: ...
def validate_section(raw: Mapping[str, Any], section: str, source: str | Path) -> BaseModel:
    """Validate a parsed config file that holds one section, and return the section model.

    Args:
        raw: The parsed file: a mapping whose only key is ``section``.
        section: The section name, a key of ``SECTION_MODELS``.
        source: Where ``raw`` came from, for the error message.

    Raises:
        ValueError: If the only top-level key is not ``section``, the section sets a key the run
            sets at run time, or the section does not match its schema. The message starts with
            ``source``.
    """
    if list(raw) != [section]:
        raise ValueError(
            f"{source}: expected the single top-level key {section!r}, got {sorted(raw)}"
        )
    body = raw[section]
    for key in _RUN_TIME_KEYS.get(section, ()):
        if isinstance(body, Mapping) and key in body:
            raise ValueError(f"{source}: {section}.{key} is set at run time, not in a config file")
    try:
        return SECTION_MODELS[section].model_validate(body)
    except ValidationError as exc:
        raise ValueError(f"{source}: {exc}") from exc
