"""The training-checkpoint format: its writer, its reader, the keys each reader needs, and resume.

Serialization: ``torch.save`` (pickle) of the full training state, which a resume reads back
with ``weights_only=True``.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from mermaidseg.config import to_plain_dict

if TYPE_CHECKING:
    from mermaidseg.model.meta import MetaModel

logger = logging.getLogger(__name__)

# Keys `write_checkpoint` writes that a weights-only load, a resume and an export read.
MODEL_CHECKPOINT_KEYS = ("model_state_dict", "lineage")
RESUME_CHECKPOINT_KEYS = (
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "warmup_iters_completed",
    "global_step",
    "epoch",
    "epoch_complete",
    "lineage",
)
EXPORT_CHECKPOINT_KEYS = ("config", "model_state_dict", "epoch", "global_step", "lineage")


def checkpoint_dir(output_dir: str | Path, run_name: str) -> Path:
    """``<output_dir>/model_checkpoints/<run_name>``, where one run keeps its files."""
    return Path(output_dir) / "model_checkpoints" / run_name


def prune_rolling_checkpoints(
    directory: str | Path, keep_name: str, prefix: str = "model_preempt"
) -> None:
    """Remove other rolling preempt checkpoints in ``directory``.

    Interval checkpoints (``model_step*``) use another prefix and are left in place,
    as are ``model_epoch*`` files from older runs. ``.partial`` files from an interrupted atomic save are removed
    too. ``keep_name`` is the checkpoint that was just renamed into place.
    """
    if not prefix or not os.path.isdir(directory):
        return
    for entry in os.listdir(directory):
        if entry == keep_name or not entry.startswith(prefix):
            continue
        path = os.path.join(directory, entry)
        try:
            os.remove(path)
        except OSError:
            logger.warning("Failed to remove old rolling checkpoint %s", path)


def _to_python(value: Any) -> Any:
    """``value`` as Python floats and lists, which ``torch.load(weights_only=True)`` accepts."""
    if isinstance(value, (np.ndarray, np.generic, torch.Tensor)):
        return value.tolist()
    return value


def write_checkpoint(
    path: str | Path,
    meta_model: MetaModel,
    *,
    config: Any,
    lineage: dict[str, Any],
    epoch: int,
    epoch_complete: bool,
    metrics: Mapping[str, Any],
    atomic: bool = False,
) -> None:
    """Write the training state of ``meta_model`` to ``path``.

    ``epoch_complete`` is false for a mid-epoch step checkpoint so a resume continues that
    epoch instead of skipping it. ``lineage`` is stored in every checkpoint so an export
    reads the lineage of the session that wrote it.

    ``atomic=True`` writes ``<path>.partial`` and renames it into place, so a kill during
    ``torch.save`` does not leave a truncated file at ``path``. The rolling preempt
    checkpoints and the end-of-run ``model_final`` checkpoint use this. Interval
    checkpoints keep the direct write.

    The live module stays on its device. A detached CPU copy of the state dict is saved
    so a DDP reducer keeps the parameter storage it was built with.
    """
    path = Path(path)
    checkpoint: dict[str, Any] = {
        "config": to_plain_dict(config),
        "model_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in meta_model.model.state_dict().items()
        },
        "optimizer_state_dict": meta_model.optimizer.state_dict(),
        "epoch": epoch,
        "epoch_complete": bool(epoch_complete),
        "global_step": int(meta_model.global_step),
        "warmup_iters_completed": int(meta_model.warmup_iters_completed),
        "timestamp": time.strftime("%Y%m%d%H%M%S"),
        "metrics": {key: _to_python(value) for key, value in metrics.items()},
        "scheduler_state_dict": meta_model.scheduler.state_dict(),
        "lineage": lineage,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    if atomic:
        partial_path = path.with_name(path.name + ".partial")
        torch.save(checkpoint, partial_path)
        os.replace(partial_path, path)
    else:
        if path.exists():
            logger.warning(
                "Checkpoint file already exists and will be overwritten: %s. "
                "Use a different output dir or run name when resuming training "
                "to avoid silently overwriting prior checkpoints.",
                path,
            )
        torch.save(checkpoint, path)
    logger.info("Checkpoint saved locally: %s", path)


def read_checkpoint(path: str | Path, required_keys: Sequence[str]) -> dict:
    """Load a checkpoint onto the CPU with ``weights_only=True`` and check its keys.

    Raises:
        RuntimeError: If the file cannot be loaded or lacks a required key; the message names
            ``path``.
    """
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as err:
        raise RuntimeError(f"cannot load checkpoint {str(path)!r}: {err}") from err
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"checkpoint {str(path)!r} is not a dict")
    missing = [key for key in required_keys if key not in checkpoint]
    if missing:
        raise RuntimeError(f"checkpoint {str(path)!r} is missing required keys {missing}")
    return checkpoint


def load_model_weights(meta_model: MetaModel, checkpoint: dict) -> None:
    """Load the model weights of a loaded ``checkpoint`` into ``meta_model``, strictly."""
    meta_model.model.load_state_dict(checkpoint["model_state_dict"], strict=True)


def restore_training_state(meta_model: MetaModel, checkpoint: dict) -> int:
    """Load the weights, optimizer, schedules and step counters of a resume ``checkpoint``.

    Returns:
        The epoch the resumed run starts at: ``epoch + 1`` after an epoch-boundary checkpoint,
        ``epoch`` after a mid-epoch ``model_step*`` checkpoint (``epoch_complete`` false).
    """
    load_model_weights(meta_model, checkpoint)
    # The state tensors are on the CPU; `optimizer.load_state_dict` casts them to each param's
    # device. The model was loaded in place (same Parameter objects the optimizer references).
    meta_model.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    meta_model.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    meta_model.warmup_iters_completed = int(checkpoint["warmup_iters_completed"])
    # LinearLR is chainable: its next factor depends on last_epoch, which the optimizer's
    # restored LR already reflects.
    if meta_model.warmup_scheduler is not None:
        meta_model.warmup_scheduler.last_epoch = meta_model.warmup_iters_completed
    meta_model.global_step = int(checkpoint["global_step"])
    meta_model.resuming_within_epoch = not bool(checkpoint["epoch_complete"])
    if checkpoint["epoch_complete"]:
        return int(checkpoint["epoch"]) + 1
    return int(checkpoint["epoch"])
