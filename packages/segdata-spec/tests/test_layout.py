from pathlib import Path

import pytest

from segdata_spec.layout import (
    cache_path,
    feature_key,
    feature_set_prefix,
    feature_store_prefix,
    image_prefix,
    image_store_segment,
)


@pytest.mark.parametrize("key", ["../x", "/x"])
def test_cache_path_refuses_a_key_that_leaves_the_cache(key):
    with pytest.raises(ValueError, match="outside the cache"):
        cache_path(Path("cache"), "bucket", key)


def test_cache_path_refuses_a_bucket_that_leaves_the_cache():
    with pytest.raises(ValueError, match="bucket"):
        cache_path(Path("cache"), "..", "key")


@pytest.mark.parametrize(
    "call",
    [
        lambda: feature_store_prefix("", "fam"),
        lambda: feature_key("store", "fam", "img", "a..b"),
        lambda: feature_set_prefix("ds", "20261120-abcdef1", "Upper"),
    ],
    ids=["empty-store", "dotdot-suffix", "uppercase-set-family"],
)
def test_feature_layout_helpers_refuse_an_unsafe_segment(call):
    with pytest.raises(ValueError, match="segment"):
        call()


def test_image_prefix_refuses_a_dataset_that_is_not_a_key_segment():
    with pytest.raises(ValueError, match="segment"):
        image_prefix("Catlin_2023")


@pytest.mark.parametrize("dataset", ["coralnet", "ucsd_mosaics", "a.b-c"])
def test_image_store_segment_inverts_image_prefix(dataset):
    assert image_store_segment(image_prefix(dataset)) == dataset


@pytest.mark.parametrize("prefix", ["images/a/b/", "other/a/"])
def test_image_store_segment_refuses_a_prefix_not_of_the_form_images_segment(prefix):
    with pytest.raises(ValueError, match="image store"):
        image_store_segment(prefix)
