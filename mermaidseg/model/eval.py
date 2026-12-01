"""Metric accumulation for segmentation and concept predictions."""

import torch
from torchmetrics.classification import Accuracy
from torchmetrics.metric import Metric

from mermaidseg.dataset_reconciliation.concept_ranks import ConceptCode, ConceptLayout
from mermaidseg.model.concept_metrics import dense_rank_targets
from mermaidseg.model.models import class_predictions


class Evaluator:
    """Base evaluator for machine learning models.

    Accumulates metrics across batches and supports both multiclass and binary tasks.
    ``MetaModel`` updates the metrics with target-space labels each batch.

    Attributes:
        device: Device metrics tensors are moved to.
        num_classes: Number of output (target) classes.
    """

    def __init__(
        self,
        num_classes: int,
        device: str | torch.device,
        concept_value2id: dict[str, dict[str, list[int]]],
    ) -> None:
        """Build the accuracy and per-concept accuracy metrics on the target device.

        Args:
            num_classes: Number of output (target) classes.
            device: Device metrics tensors are moved to.
            concept_value2id: Concept name to value-to-id mapping.
        """
        self.device = device
        self.num_classes = num_classes
        self.concept_layout = ConceptLayout.from_concept_value2id(concept_value2id)
        self._binary_accuracy_metrics: dict[str, Metric] = {}

        self._accuracy = Accuracy(
            task="multiclass" if num_classes > 2 else "binary",
            num_classes=num_classes,
            ignore_index=0,
        ).to(device)

        self.concept_metric_dict: dict[str, Metric] = {}
        for rank in self.concept_layout.ranks:
            self.concept_metric_dict[f"accuracy/{rank.rank}"] = Accuracy(
                task="multiclass",
                num_classes=rank.width + 1,
                ignore_index=0,
            ).to(self.device)
        for concept in self.concept_layout.binary_names:
            self._binary_accuracy_metrics[concept] = Accuracy(
                task="multiclass",
                num_classes=3,
                ignore_index=0,
            ).to(self.device)

    def update(
        self,
        outputs: torch.Tensor,
        target_labels: torch.Tensor,
        concept_outputs: torch.Tensor,
        target_concepts: torch.Tensor,
    ) -> None:
        """Accumulate one batch into the class and concept metrics.

        Args:
            outputs: Class logits ``(B, C, h, w)``.
            target_labels: Target class ids.
            concept_outputs: Concept outputs ``(B, num_concepts, h, w)``.
            target_concepts: Concept labels shaped like ``concept_outputs``.
        """
        preds = class_predictions(outputs)
        self._accuracy.update(preds, target_labels)
        self.evaluate_concepts(concept_outputs, target_concepts)

    def compute_and_reset(self) -> dict[str, float]:
        """Compute every metric, reset them, and return the results by metric name.

        Distributed: torchmetrics sums each metric's state over ranks in ``compute()``.
        """
        results = {"accuracy": float(self._accuracy.compute().item())}
        self._accuracy.reset()
        results.update(self._compute_concept_metric_results())
        return results

    def _compute_concept_metric_results(self) -> dict[str, float]:
        if not self.concept_metric_dict and not self._binary_accuracy_metrics:
            return {}
        metric_results: dict[str, float] = {}
        for metric_name in self.concept_metric_dict:
            value = self.concept_metric_dict[metric_name].compute().cpu().numpy()
            if value.ndim == 0:
                metric_results[metric_name] = float(value.item())
            else:
                metric_results[metric_name] = float(value.mean())
            self.concept_metric_dict[metric_name].reset()

        if self._binary_accuracy_metrics:
            binary_values = []
            for metric in self._binary_accuracy_metrics.values():
                value = metric.compute().cpu().numpy()
                binary_values.append(float(value.item() if value.ndim == 0 else value.mean()))
                metric.reset()
            metric_results["accuracy/multi_hot"] = sum(binary_values) / len(binary_values)

        return metric_results

    def evaluate_concepts(
        self, concept_outputs: torch.Tensor, concept_labels: torch.Tensor
    ) -> None:
        """Update concept accuracy metrics for taxonomic and binary concepts."""
        for rank in self.concept_layout.ranks:
            concept_labels_order = concept_labels[:, rank.start : rank.stop, ...]
            concept_outputs_order = concept_outputs[:, rank.start : rank.stop, ...]

            # Dense ids: 0 is not_given (ignored by the metric), d >= 1 is channel d - 1.
            dense_target = dense_rank_targets(concept_labels_order)
            dense_pred = concept_outputs_order.argmax(dim=1) + 1

            self.concept_metric_dict[f"accuracy/{rank.rank}"].update(dense_pred, dense_target)

        tail = self.concept_layout.binary_offset
        concept_labels_binary = concept_labels[:, tail:, ...]
        concept_outputs_binary = concept_outputs[:, tail:, ...]
        concept_outputs_binary = (concept_outputs_binary > 0.5).float()
        concept_outputs_binary += ConceptCode.FALSE
        for channel, concept in enumerate(self.concept_layout.binary_names):
            self._binary_accuracy_metrics[concept].update(
                concept_outputs_binary[:, channel : channel + 1, ...],
                concept_labels_binary[:, channel : channel + 1, ...],
            )
