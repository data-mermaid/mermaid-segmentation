"""Class and concept accuracy metrics accumulated by the Evaluator."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from mermaidseg.model.eval import Evaluator

# Channels: kingdom (2), then the binary concepts bleached and sand. Taxonomic values are
# per-level id lists; binary values are ints.
CONCEPT_VALUE2ID: dict[str, dict[Any, Any]] = {
    "kingdom": {"not_given": [0, 0], "a": [2, 1], "b": [1, 2]},
    "bleached": {"not_given": 0, "FALSE": 1, "TRUE": 2},
    "sand": {"not_given": 0, "FALSE": 1, "TRUE": 2},
}


def _evaluator() -> Evaluator:
    return Evaluator(num_classes=3, device="cpu", concept_value2id=CONCEPT_VALUE2ID)


def _batch(
    kingdom_labels: list[list[float]],
    kingdom_scores: list[list[float]],
    bleached: tuple[list[float], list[float]],
    sand: tuple[list[float], list[float]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Concept outputs and labels of shape (1, 4, 1, W): two kingdom channels, then two binary."""
    labels = torch.tensor([*kingdom_labels, bleached[0], sand[0]]).reshape(1, 4, 1, -1)
    outputs = torch.tensor([*kingdom_scores, bleached[1], sand[1]]).reshape(1, 4, 1, -1)
    return outputs, labels


def _mixed_batch() -> tuple[torch.Tensor, torch.Tensor]:
    """Four pixels; kingdom labels 1, 2, not_given, 2 against predictions 1, 1, -, 2.

    Bleached labels 2, 1, 0, 1 against thresholded predictions 2, 2, -, 2; sand labels 1, 2, 0, 2
    against 1, 2, -, 1. Ignored pixels (label 0) score nothing.
    """
    return _batch(
        kingdom_labels=[[2.0, 1.0, 0.0, 1.0], [1.0, 2.0, 0.0, 2.0]],
        kingdom_scores=[[0.9, 0.9, 0.5, 0.2], [0.1, 0.1, 0.5, 0.8]],
        bleached=([2.0, 1.0, 0.0, 1.0], [0.9, 0.8, 0.1, 0.9]),
        sand=([1.0, 2.0, 0.0, 2.0], [0.1, 0.9, 0.1, 0.1]),
    )


def _class_batch(predicted: list[int], target: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Class logits (1, 3, 1, W) that argmax to ``predicted``, and target ids (1, 1, W)."""
    logits = torch.nn.functional.one_hot(torch.tensor(predicted), num_classes=3).float()
    return logits.T.reshape(1, 3, 1, -1), torch.tensor(target).reshape(1, 1, -1)


def test_update_then_compute_and_reset_scores_classes_ranks_and_binary_concepts():
    evaluator = _evaluator()
    concept_outputs, concept_labels = _mixed_batch()
    # Labels 1, 2, ignored, 2 against predictions 1, 1, -, 2: 2 of 3 labelled pixels are right.
    outputs, target_labels = _class_batch(predicted=[1, 1, 0, 2], target=[1, 2, 0, 2])

    evaluator.update(outputs, target_labels, concept_outputs, concept_labels)
    results = evaluator.compute_and_reset()

    # Kingdom: 2 of the 3 labelled pixels are right. Bleached 1/3 and sand 2/3 average to 0.5.
    assert results == {
        "accuracy": pytest.approx(2 / 3),
        "accuracy/kingdom": pytest.approx(2 / 3),
        "accuracy/multi_hot": pytest.approx(0.5),
    }
    assert all(type(value) is float for value in results.values())


def test_a_label_row_without_a_true_code_is_not_given_for_the_rank_accuracy():
    evaluator = Evaluator(
        num_classes=3,
        device="cpu",
        concept_value2id={
            "kingdom": {"not_given": [0, 0, 0], "a": [2, 1, 1], "b": [1, 2, 1], "c": [1, 1, 2]}
        },
    )
    # Pixels are columns: (1,2,1) is class 1, (0,0,0) is not given, (1,0,1) and (1,1,1) hold no
    # TRUE code. The prediction is class 1 on every pixel, right only on the first.
    labels = torch.tensor([[1.0, 0.0, 1.0, 1.0], [2.0, 0.0, 0.0, 1.0], [1.0, 0.0, 1.0, 1.0]])
    outputs = torch.tensor([[0.1] * 4, [0.8] * 4, [0.1] * 4])
    class_outputs, target_labels = _class_batch(predicted=[1, 1, 1, 1], target=[1, 0, 0, 0])

    evaluator.update(
        class_outputs, target_labels, outputs.reshape(1, 3, 1, 4), labels.reshape(1, 3, 1, 4)
    )

    assert evaluator.compute_and_reset() == {
        "accuracy": pytest.approx(1.0),
        "accuracy/kingdom": pytest.approx(1.0),
    }


def test_compute_and_reset_leaves_the_next_result_to_the_batches_after_it():
    evaluator = _evaluator()
    concept_outputs, concept_labels = _mixed_batch()
    outputs, target_labels = _class_batch(predicted=[1, 1, 0, 2], target=[1, 2, 0, 2])
    evaluator.update(outputs, target_labels, concept_outputs, concept_labels)
    evaluator.compute_and_reset()
    perfect_outputs, perfect_labels = _batch(
        kingdom_labels=[[2.0, 1.0], [1.0, 2.0]],
        kingdom_scores=[[0.9, 0.1], [0.1, 0.9]],
        bleached=([2.0, 1.0], [0.9, 0.1]),
        sand=([2.0, 1.0], [0.9, 0.1]),
    )
    class_outputs, class_targets = _class_batch(predicted=[1, 2], target=[1, 2])

    evaluator.update(class_outputs, class_targets, perfect_outputs, perfect_labels)

    assert evaluator.compute_and_reset() == {
        "accuracy": pytest.approx(1.0),
        "accuracy/kingdom": pytest.approx(1.0),
        "accuracy/multi_hot": pytest.approx(1.0),
    }
