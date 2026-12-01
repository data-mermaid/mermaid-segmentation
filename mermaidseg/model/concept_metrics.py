"""Shared helpers for taxonomic and multi-hot concept loss and evaluation."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from mermaidseg.dataset_reconciliation.concept_ranks import ConceptCode


def rank_targets(
    concept_labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Target class index and valid mask for one taxonomic rank slice.

    The one rule for reading a rank's 0/1/2 labels: a pixel is given when a channel holds
    ``ConceptCode.TRUE`` and its class is that channel. The loss and the evaluation read ranks
    through this function. ``TaxonomicRankAccuracy.update`` keeps a numpy copy of the rule, the one
    deliberate exception, because its accumulators must stay picklable and numpy.

    Args:
        concept_labels: Rank slice of shape ``(B, C_rank, ...)`` with 0=not_given, 1=inactive,
            2=active codes.

    Returns:
        ``(index, valid)``, both of shape ``(B, ...)``: the 0-based class index (0 where not
        valid) and whether the pixel is given.
    """
    active = concept_labels.eq(ConceptCode.TRUE)
    valid_mask = active.any(dim=1)
    target_idx = active.float().argmax(dim=1).long()
    return target_idx, valid_mask


def dense_rank_targets(concept_labels: torch.Tensor) -> torch.Tensor:
    """Dense target ids for one taxonomic rank slice: 0 is not given, else class index + 1.

    Args:
        concept_labels: Rank slice of shape ``(B, C_rank, ...)`` as for :func:`rank_targets`.

    Returns:
        Integer tensor of shape ``(B, ...)``.
    """
    index, valid = rank_targets(concept_labels)
    return torch.where(valid, index + 1, torch.zeros_like(index))


def reduce_masked_loss(
    per_element: torch.Tensor,
    mask: torch.Tensor,
    *,
    per_pixel_loss_weight: float,
    per_image_loss_weight: float,
) -> torch.Tensor:
    """Blend a batch-wide per-pixel mean with a per-image mean of a masked loss.

    Densely and sparsely annotated images are handled by two complementary reductions that
    are combined additively:

    - The per-pixel term averages every valid element across the whole batch equally, so
      densely annotated images (with many valid pixels) dominate.
    - The per-image term first averages the valid elements within each image, then averages
      those per-image values across images that have at least one valid element, so every
      image contributes equally regardless of how densely it is annotated. Images with no
      valid elements are excluded rather than counted as zero loss.

    Args:
        per_element: Unreduced loss with shape ``(B, ...)``.
        mask: Boolean/float mask with the same shape as ``per_element``.
        per_pixel_loss_weight: Weight applied to the batch-wide per-pixel mean.
        per_image_loss_weight: Weight applied to the per-image mean.

    Returns:
        A scalar tensor equal to
        ``per_pixel_loss_weight * per_pixel_mean + per_image_loss_weight * per_image_mean``.
        An empty ``mask`` gives 0 with zero gradients.
    """
    mask = mask.to(per_element.dtype)
    masked = per_element * mask

    # Clamped denominators keep an empty mask at 0 without a data-dependent host branch.
    per_pixel_mean = masked.sum() / mask.sum().clamp(min=1)

    batch_size = per_element.shape[0]
    per_image_sum = masked.reshape(batch_size, -1).sum(dim=1)
    per_image_count = mask.reshape(batch_size, -1).sum(dim=1)
    images_with_valid = per_image_count.gt(0).sum().clamp(min=1)
    # An image with no valid element has a zero sum, so it adds nothing to the numerator.
    per_image_mean = (per_image_sum / per_image_count.clamp(min=1)).sum() / images_with_valid

    return per_pixel_loss_weight * per_pixel_mean + per_image_loss_weight * per_image_mean


def calculate_taxonomic_rank_loss(
    concept_outputs: torch.Tensor,
    concept_labels: torch.Tensor,
    *,
    per_pixel_loss_weight: float = 0.0,
    per_image_loss_weight: float = 1.0,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Cross-entropy on raw logits for the active taxonomic class; masked where not_given or none."""
    num_channels = concept_outputs.size(1)
    if concept_labels.size(1) != num_channels:
        raise ValueError(
            "Taxonomic label/output channel mismatch: "
            f"labels {concept_labels.size(1)} vs outputs {num_channels}"
        )

    target_idx, valid_mask = rank_targets(concept_labels)

    target_idx = target_idx.clamp(0, num_channels - 1)
    flat_target = target_idx.reshape(-1)

    flat_logits = concept_outputs.permute(0, 2, 3, 1).reshape(-1, num_channels)
    per_pixel = F.cross_entropy(
        flat_logits, flat_target, reduction="none", label_smoothing=label_smoothing
    )

    per_pixel = per_pixel.reshape(valid_mask.shape)
    return reduce_masked_loss(
        per_pixel,
        valid_mask,
        per_pixel_loss_weight=per_pixel_loss_weight,
        per_image_loss_weight=per_image_loss_weight,
    )


def calculate_multi_hot_concept_loss(
    concept_outputs: torch.Tensor,
    concept_labels: torch.Tensor,
    *,
    per_pixel_loss_weight: float = 0.0,
    per_image_loss_weight: float = 1.0,
) -> torch.Tensor:
    """BCE loss for multi-hot concepts with 0=invalid, 1=False, 2=True encoding.

    ``concept_outputs`` are raw logits scored with ``binary_cross_entropy_with_logits``.
    """
    concept_mask = concept_labels.ne(ConceptCode.NOT_GIVEN)

    targets = torch.clamp(concept_labels - ConceptCode.FALSE, 0.01, 0.99)
    per_element_loss = F.binary_cross_entropy_with_logits(
        concept_outputs, targets, reduction="none"
    )
    return reduce_masked_loss(
        per_element_loss,
        concept_mask.detach(),
        per_pixel_loss_weight=per_pixel_loss_weight,
        per_image_loss_weight=per_image_loss_weight,
    )
