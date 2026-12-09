"""Tests for the pure nodes of the ``<name>_raw_ingest`` pipelines."""

from __future__ import annotations

from typing import Any

import pytest

from segdata_etl.pipelines.raw_ingest.nodes import check_inputs


@pytest.mark.parametrize(
    ("data_dir", "overwrite", "skip_existing", "match"),
    [
        (None, False, True, "data_dir"),
        ("relative/raw", False, True, "data_dir"),
        ("/abs/raw", "flase", True, "overwrite"),
        ("/abs/raw", False, "flase", "skip_existing"),
    ],
    ids=["null-data-dir", "relative-data-dir", "string-overwrite", "string-skip-existing"],
)
def test_check_inputs_refuses_a_bad_param(
    data_dir: Any, overwrite: Any, skip_existing: Any, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        check_inputs(data_dir, overwrite, skip_existing, workers=1)
