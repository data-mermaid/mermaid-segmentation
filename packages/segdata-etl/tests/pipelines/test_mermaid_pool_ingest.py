"""``kedro run --pipelines=mermaid_pool_ingest``: its pure nodes and its staged MERMAID part."""

from __future__ import annotations

from typing import Any, cast

import pandas as pd
import pytest

from segdata_etl.catalog_datasets import PinnedTaxonomy
from segdata_etl.datasets.mermaid import AnnotationsFile
from segdata_etl.pipelines.mermaid_pool_ingest.nodes import check_inputs
from segdata_spec.git import Publishable


@pytest.mark.parametrize("cutoff", [None, 20260812, "2026-13-01"])
def test_check_inputs_refuses_a_cutoff_that_is_not_an_iso_date_string(cutoff: Any) -> None:
    annotations = AnnotationsFile(
        pd.DataFrame({"updated_on": [pd.Timestamp("2026-08-01", tz="UTC")]}),
        etag="e",
        last_modified="2026-08-02T00:00:00+00:00",
        uri="s3://bucket/annotations.parquet",
    )

    with pytest.raises(ValueError, match="annotation_date_cutoff"):
        check_inputs(cast(Publishable, None), cast(PinnedTaxonomy, None), annotations, cutoff)
