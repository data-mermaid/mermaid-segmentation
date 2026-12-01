"""Metric accumulation for segmentation and concept predictions."""

import torch
from torchmetrics.classification import Accuracy
from torchmetrics.metric import Metric

from mermaidseg.dataset_reconciliation.concept_ranks import ConceptCode, ConceptLayout
from mermaidseg.model.concept_metrics import rank_targets


class Evaluator:
    """Base evaluator for machine learning models.

    Accumulates metrics across batches and supports both multiclass and binary tasks.
    ``MetaModel`` updates the metrics with target-space labels each batch.

    Attributes:
        metric_dict: Metrics to accumulate and compute.
        device: Device metrics tensors are moved to.
        num_classes: Number of output (target) classes.
    """

    metric_dict: dict[str, Metric]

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

        self.metric_dict = {
            "accuracy": Accuracy(
                task="multiclass" if num_classes > 2 else "binary",
                num_classes=num_classes,
                ignore_index=0,
            ).to(device),
        }

        self.metric_dict = {
            metric_name: metric.to(device) for metric_name, metric in self.metric_dict.items()
        }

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

    def compute_concept_metric_results(self) -> dict[str, float]:
        """Compute and reset the concept metrics, returning results by metric name."""
        return self._compute_concept_metric_results()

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

            index, valid = rank_targets(concept_labels_order)
            # Dense ids: 0 is not_given (ignored by the metric), d >= 1 is channel d - 1.
            dense_target = torch.where(valid, index + 1, torch.zeros_like(index))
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
