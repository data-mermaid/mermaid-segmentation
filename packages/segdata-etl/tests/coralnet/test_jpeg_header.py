"""Tests for the JPEG SOF parser."""

from __future__ import annotations

import pytest

from segdata_etl.common.jpeg_header import _find_sof_dimensions


def test_find_sof_dimensions_handles_padding(jpeg_extended_bytes):
    height, width = _find_sof_dimensions(jpeg_extended_bytes)
    assert (width, height) == (640, 480)


def test_find_sof_dimensions_returns_none_for_garbage(jpeg_corrupt_bytes):
    assert _find_sof_dimensions(jpeg_corrupt_bytes) is None


@pytest.mark.parametrize("marker", [0xC0, 0xC2])
def test_find_sof_dimensions_various_sof_markers(make_jpeg, marker):
    data = make_jpeg(800, 600, sof_marker=marker)
    height, width = _find_sof_dimensions(data)
    assert (width, height) == (800, 600)


@pytest.mark.parametrize("marker", [0xC4], ids=["DHT"])
def test_find_sof_dimensions_ignores_non_sof_markers_in_the_sof_range(make_jpeg, marker):
    assert _find_sof_dimensions(make_jpeg(800, 600, sof_marker=marker)) is None
