"""The train augmentation allowlist and the Normalize every compiled transform ends in."""

from __future__ import annotations

import albumentations as A
import pytest

from mermaidseg.data.transforms import compile_transform
from mermaidseg.inference.preprocess import IMAGENET_MEAN, IMAGENET_STD


def test_train_transform_ends_in_imagenet_normalize():
    transform = compile_transform({"HorizontalFlip": {"p": 0.5}, "ColorJitter": {"hue": 0.03}})
    assert [type(t) for t in transform.transforms] == [A.HorizontalFlip, A.ColorJitter, A.Normalize]
    normalize = transform.transforms[-1]
    assert tuple(normalize.mean) == pytest.approx(IMAGENET_MEAN)
    assert tuple(normalize.std) == pytest.approx(IMAGENET_STD)


def test_yaml_normalize_is_rejected_by_the_allowlist():
    with pytest.raises(ValueError, match="'Normalize'"):
        compile_transform({"Normalize": {"mean": [0, 0, 0], "std": [1, 1, 1]}})
