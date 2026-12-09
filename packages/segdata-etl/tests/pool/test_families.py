"""Tests for the pool family rules."""

from __future__ import annotations

import pytest

from segdata_etl.pool.families import family_rules


def test_an_unknown_family_is_refused_by_name():
    with pytest.raises(ValueError, match="nope"):
        family_rules("nope")
