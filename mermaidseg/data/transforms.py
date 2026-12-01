"""The albumentations transforms of the data path: the train augmentations and the eval resize.

``mermaidseg.inference.preprocess`` defines the normalization constants and reproduces the eval
transform with OpenCV for serving.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import albumentations as A

from mermaidseg.config import lookup_class
from mermaidseg.inference.preprocess import CV2_INTERPOLATION, IMAGENET_MEAN, IMAGENET_STD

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
