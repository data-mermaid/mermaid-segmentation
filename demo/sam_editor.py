"""SAM 2.1 point prompting for the concept explorer's mask editing (transformers ``Sam2Model``)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

DEFAULT_SAM_MODEL = "facebook/sam2.1-hiera-large"


@dataclass
class SamImage:
    """Cached SAM image embedding of one display image."""

    embeddings: list[torch.Tensor]
    size: tuple[int, int]  # (H, W)


class SamSegmenter:
    def __init__(
        self, model_id: str = DEFAULT_SAM_MODEL, device: torch.device | str = "cuda"
    ) -> None:
        from transformers import Sam2Model, Sam2Processor

        self.device = torch.device(device)
        self.processor = Sam2Processor.from_pretrained(model_id)
        self.model = Sam2Model.from_pretrained(model_id).to(self.device).eval()
        logger.info("Loaded SAM %s on %s", model_id, self.device)

    @torch.no_grad()
    def embed(self, rgb: NDArray[np.uint8]) -> SamImage:
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        embeddings = self.model.get_image_embeddings(inputs["pixel_values"])
        return SamImage(embeddings=embeddings, size=(int(rgb.shape[0]), int(rgb.shape[1])))

    @torch.no_grad()
    def segment(self, image: SamImage, points: list[tuple[int, int, int]]) -> NDArray[np.bool_]:
        """Mask for ``(x, y, label)`` points in display pixels. One point: the most confident of SAM's three
        candidates; several points: SAM's single-mask output."""
        h, w = image.size
        prompt = self.processor(
            input_points=[[[[float(x), float(y)] for x, y, _ in points]]],
            input_labels=[[[int(lbl) for _, _, lbl in points]]],
            original_sizes=[[h, w]],
            return_tensors="pt",
        ).to(self.device)
        multimask = len(points) == 1
        out = self.model(
            image_embeddings=image.embeddings,
            input_points=prompt["input_points"],
            input_labels=prompt["input_labels"],
            multimask_output=multimask,
        )
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), [[h, w]])[0][0]  # (M, H, W)
        best = int(out.iou_scores[0, 0].argmax()) if multimask else 0
        return masks[best].numpy().astype(bool)
