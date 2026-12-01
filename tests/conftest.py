"""Shared fixtures for mermaidseg test suite."""

from __future__ import annotations

import os

# Set before torch/albumentations import so spawned workers inherit it and skip the PyPI check.
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from mermaidseg.config import (
    REPO_ROOT,
    LoaderConfig,
    LoggerConfig,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    RunConfig,
    SchedulerConfig,
    TaxonomicLossConfig,
    TrainingConfig,
)
from mermaidseg.data.config import DataSection
from mermaidseg.dataset_reconciliation.concept_ranks import TAXONOMIC_CONCEPTS
from mermaidseg.io import load_section


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Let ``live`` and ``integration`` tests reach the network; everything else is socket-guarded."""
    for item in items:
        if item.get_closest_marker("live") or item.get_closest_marker("integration"):
            item.add_marker(pytest.mark.enable_socket)


NUM_CLASSES = 4
IMAGE_SIZE = (56, 56)

# Two values per taxonomic rank plus one binary concept: 2 * 6 + 1 channels.
CBM_CONCEPT_VALUE2ID = {
    **{rank: {"not_given": [0, 0], "a": [2, 1], "b": [1, 2]} for rank in TAXONOMIC_CONCEPTS},
    "bleached": {"not_given": 0, False: 1, True: 2},
}
CBM_NUM_CONCEPTS = 2 * len(TAXONOMIC_CONCEPTS) + 1


def cbm_concept_lookup() -> torch.Tensor:
    """``(NUM_CLASSES, C)`` concept rows: label 1 is all ``a``, 2 all ``b``, 3 ``a`` unbleached."""
    a, b = [2.0, 1.0], [1.0, 2.0]
    rows = [
        [0.0] * CBM_NUM_CONCEPTS,
        a * len(TAXONOMIC_CONCEPTS) + [1.0],
        b * len(TAXONOMIC_CONCEPTS) + [2.0],
        a * len(TAXONOMIC_CONCEPTS) + [0.0],
    ]
    return torch.tensor(rows)


class FakeMetaModel:
    """Minimal MetaModel substitute used by Logger tests."""

    def __init__(
        self,
        run_name: str = "test-run",
        num_classes: int = 3,
        num_concepts: int = CBM_NUM_CONCEPTS,
    ):
        self.run_name = run_name
        self.num_classes = num_classes
        self.num_concepts = num_concepts
        self.device = "cpu"
        self.device_type = "cpu"
        self.global_step = 0
        self.warmup_iters_completed = 0
        self.model = nn.Linear(4, num_classes)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.01)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1)


# The committed config files of the final run; test configs start from them.
COMMITTED_CONFIG_PATHS = {
    "data": REPO_ROOT / "configs" / "data_config.yaml",
    "model": REPO_ROOT / "configs" / "model_config_cbm_dpt_lora_vitl.yaml",
    "training": REPO_ROOT / "configs" / "training_config_cbm_final.yaml",
    "logger": REPO_ROOT / "configs" / "logger_config.yaml",
}


def training_config(**overrides: Any) -> TrainingConfig:
    """The committed training section with ``overrides``; a dict merges into a nested section."""
    merged = load_section(COMMITTED_CONFIG_PATHS["training"], "training").model_dump(
        exclude_unset=True
    )
    for key, value in overrides.items():
        merged[key] = {**merged[key], **value} if isinstance(value, dict) else value
    return TrainingConfig.model_validate(merged)


@pytest.fixture()
def make_config():
    """Factory for the CBM test config whose ``logger`` section the keyword sets.

    ``make_config(logger={"tracker": "mlflow", "experiment_name": "e", "train_log_interval": 1})``
    replaces the wandb logger section.
    """

    def _factory(logger: dict[str, Any] | None = None) -> RunConfig:
        cfg = cbm_test_config()
        if logger is not None:
            cfg.logger = LoggerConfig.model_validate(logger)
        return cfg

    return _factory


def _tiny_training_config() -> TrainingConfig:
    """A training section with every key MetaModel reads and no committed pin.

    LoRA and other parameters get distinct learning rates, the schedule keeps them constant (no
    warmup, LinearLR factors of 1), and the taxonomic term is off.
    """
    return TrainingConfig(
        detach_concepts=True,
        concept_mapping_path="configs/class_to_concepts.csv",
        concept_removal="",
        concept_source_mask="",
        loss=LossConfig(
            type="ConceptBottleneckLoss",
            lambda_weight=1.0,
            ignore_index=0,
            per_pixel_loss_weight=0.0,
            per_image_loss_weight=1.0,
        ),
        taxonomic_loss=TaxonomicLossConfig(
            ambiguity_policy="permissive", kl_weight=0.0, kl_stop_grad_coarse=True
        ),
        epochs=1,
        max_grad_norm=1.0,
        optimizer=OptimizerConfig(type="AdamW", weight_decay=0.0, lora_lr=1e-5, dpt_lr=5e-5),
        scheduler=SchedulerConfig(
            type="LinearLR",
            start_factor=1.0,
            end_factor=1.0,
            total_iters=1,
            step_every="iteration",
            warmup_iters=0,
            warmup_start_factor=1.0,
        ),
        mixed_precision=False,
        mixed_precision_dtype="bfloat16",
        iterations_per_val_epoch=1,
        iterations_per_train_epoch=1,
        batch_size=2,
        seed=0,
        loader=LoaderConfig(prefetch_factor=2, val_prefetch_factor=2),
        stall_dump_sec=180,
        world_size=1,
        grad_accum_steps=1,
        train_metrics_every=1,
        checkpoint_every_steps=1,
        class_subset=[],
        padding=0,
        label_roll_up=False,
        label_space="",
        distributed=False,
    )


def cbm_test_config() -> RunConfig:
    """A tiny concept-bottleneck run config: a small model, a one-dataset data section."""
    return RunConfig(
        data=DataSection.model_validate(
            {
                "taxonomy": {"version": "20261121-ab12cd3", "manifest_sha256": "c" * 64},
                "datasets": {
                    "ds": {
                        "version": "v",
                        "manifest_sha256": "x" * 64,
                        "train": {"groups": "all"},
                        "val": {"groups": "all"},
                    }
                },
            }
        ),
        model=ModelConfig(
            name="ConceptBottleneckDPTLoRADINOv3",
            encoder_name="facebook/dinov3-vits16-pretrain-lvd1689m",
            input_size=list(IMAGE_SIZE),
            concept_feature_dim=8,
            out_indices=None,
            neck_hidden_sizes=[8, 8, 8, 8],
            fusion_hidden_size=8,
            reassemble_factors=[4, 2, 1, 0.5],
            lora_r=2,
            lora_alpha=4,
            lora_dropout=0.0,
            lora_target_modules=["q_proj"],
            lora_bias="none",
        ),
        training=_tiny_training_config(),
        logger=LoggerConfig.model_validate(
            {
                "tracker": "wandb",
                "wandb_project": "mermaidseg",
                "wandb_entity": None,
                "train_log_interval": 1,
            }
        ),
    )


@pytest.fixture()
def minimal_config() -> RunConfig:
    """The CBM test config, for MetaModel instantiation with a mocked DINOv3 encoder."""
    return cbm_test_config()


@pytest.fixture()
def tiny_batch():
    """Synthetic batch for model tests: (images, masks)."""
    images = torch.randn(2, 3, *IMAGE_SIZE)
    masks = torch.randint(0, NUM_CLASSES, (2, *IMAGE_SIZE))
    return images, masks


@pytest.fixture()
def tiny_loader(tiny_batch):
    """DataLoader wrapping tiny_batch (1 batch of 2 samples)."""
    images, masks = tiny_batch
    dataset = TensorDataset(images, masks)
    return DataLoader(dataset, batch_size=2, num_workers=0)


def dinov3_encoder_mocker(monkeypatch: pytest.MonkeyPatch) -> Callable[[Any], nn.Module]:
    """AutoModel.from_pretrained mock returning a tiny encoder with a LoRA target.

    Returns a factory that patches AutoModel on a target module. Uses hidden_size=16,
    patch_size=14, 4 layers and 5 prefix tokens (CLS + 4 registers). ``q_proj`` is the
    module LoRA wraps.
    """
    hidden_size = 16
    patch_size = 14
    num_layers = 4
    num_register_tokens = 4

    class _MockEncoderConfig(SimpleNamespace):
        def to_dict(self) -> dict[str, Any]:
            return dict(vars(self))

    class _MockEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = _MockEncoderConfig(
                hidden_size=hidden_size,
                patch_size=patch_size,
                num_hidden_layers=num_layers,
                num_register_tokens=num_register_tokens,
            )
            self.embed = nn.Linear(3, hidden_size)
            self.q_proj = nn.Linear(hidden_size, hidden_size)

        def forward(self, pixel_values, **_):
            patches = nn.functional.avg_pool2d(pixel_values, patch_size).flatten(2).transpose(1, 2)
            tokens = self.embed(patches)
            prefix = tokens.new_zeros(tokens.shape[0], 1 + num_register_tokens, tokens.shape[2])
            states = self.q_proj(torch.cat([prefix, tokens], dim=1))
            return SimpleNamespace(hidden_states=(states,) * (num_layers + 1))

    def _apply_mock(target_module):
        mock_encoder = _MockEncoder()

        def _from_pretrained(*_args, **_kwargs):
            return mock_encoder

        mock_auto_model = MagicMock()
        mock_auto_model.from_pretrained = _from_pretrained
        monkeypatch.setattr(target_module, "AutoModel", mock_auto_model)
        return mock_encoder

    return _apply_mock


@pytest.fixture()
def mock_dinov3_encoder(monkeypatch):
    return dinov3_encoder_mocker(monkeypatch)


@pytest.fixture()
def make_meta_model(mock_dinov3_encoder):
    """Factory that builds a real concept-bottleneck MetaModel with a mocked encoder.

    The concept layout defaults to ``CBM_CONCEPT_VALUE2ID`` and ``cbm_concept_lookup``;
    pass ``num_concepts``, ``concept_value2id`` and ``source_to_concepts_lookup`` to override.
    """
    from mermaidseg.model.meta import MetaModel

    def _factory(
        minimal_config: RunConfig,
        *,
        run_name: str = "test-run",
        num_classes: int = NUM_CLASSES,
        device: str = "cpu",
        **extra_kwargs: Any,
    ) -> MetaModel:
        import mermaidseg.model.models

        mock_dinov3_encoder(mermaidseg.model.models)
        extra_kwargs.setdefault("num_concepts", CBM_NUM_CONCEPTS)
        extra_kwargs.setdefault("source_to_target_lookup", torch.arange(NUM_CLASSES))
        extra_kwargs.setdefault("concept_value2id", CBM_CONCEPT_VALUE2ID)
        extra_kwargs.setdefault("source_to_concepts_lookup", cbm_concept_lookup())
        return MetaModel(
            run_name=run_name,
            num_classes=num_classes,
            model_kwargs=minimal_config.model,
            training_kwargs=minimal_config.training,
            device=device,
            **extra_kwargs,
        )

    return _factory
