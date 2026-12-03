"""Metric logging helpers of the training loop."""

from __future__ import annotations

import types
from typing import Any

import numpy as np
import torch

from mermaidseg.model.epoch import _log_metric_dict, run_train_val_epoch


class _RecordingLogger:
    def __init__(self) -> None:
        self.calls: list[tuple[dict[str, object], int]] = []

    def log(self, metrics: dict[str, object], step: int) -> None:
        self.calls.append((metrics, step))


class TestLogMetricDict:
    def test_logs_each_metric_under_the_prefix_at_the_step(self):
        logger = _RecordingLogger()
        miou = np.array([0.5, 0.25])

        _log_metric_dict(logger, "validation", {"accuracy": 0.75, "miou": miou}, step=40)

        assert logger.calls == [({"validation/accuracy": 0.75, "validation/miou": miou}, 40)]


class _StubMetaModel:
    """The surface ``run_train_val_epoch`` uses; ``train_epoch`` applies ``updates`` updates."""

    def __init__(self, updates: int) -> None:
        self.updates = updates
        self.global_step = 50
        self.device_type = "cpu"
        self.model = torch.nn.Linear(1, 1)
        self.optimizer = types.SimpleNamespace(param_groups=[{"lr": 0.01}])

    def train_epoch(
        self, *_: Any, **__: Any
    ) -> tuple[float, dict[str, float], dict[str, float | int]]:
        self.global_step += self.updates
        timing = {
            "data_loading_sec": 1.0,
            "forward_sec": 2.0,
            "backward_sec": 3.0,
            "num_samples": 8,
        }
        return (0.5 if self.updates else 0.0), {"accuracy": 0.25}, timing

    def validation_epoch(self, *_: Any) -> tuple[float, dict[str, float]]:
        return 0.75, {"accuracy": 0.5}


def _logged(updates: int) -> dict[str, object]:
    """Run one epoch on the stub and return every metric it logged, merged."""
    logger = _RecordingLogger()
    run_train_val_epoch(
        _StubMetaModel(updates),  # type: ignore[arg-type]
        evaluator=None,  # type: ignore[arg-type]
        train_loader=None,  # type: ignore[arg-type]
        val_loader=object(),  # type: ignore[arg-type]
        logger=logger,  # type: ignore[arg-type]
        epoch=0,
        train_log_interval=1,
        on_optimizer_step=None,
    )
    merged: dict[str, object] = {}
    for metrics, _ in logger.calls:
        merged.update(metrics)
    return merged


class TestRunTrainValEpoch:
    def test_an_epoch_without_an_update_logs_no_train_metric_but_lr(self):
        logged = _logged(updates=0)

        assert sorted(k for k in logged if k.startswith("train/")) == ["train/lr"]
        assert logged["validation/loss"] == 0.75
        assert logged["validation/accuracy"] == 0.5

    def test_an_epoch_with_an_update_logs_its_train_loss_and_metrics(self):
        logged = _logged(updates=2)

        assert logged["train/loss"] == 0.5
        assert logged["train/accuracy"] == 0.25
