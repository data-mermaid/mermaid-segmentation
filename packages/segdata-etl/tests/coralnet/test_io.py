"""Tests for the ibis CSV reader."""

from __future__ import annotations

import pandas as pd
from s3_fake import FakeS3

from segdata_etl.datasets.coralnet.io import read_csv_via_ibis


class _StubTable:
    def __init__(self, df: pd.DataFrame):
        self._df = df

    def execute(self) -> pd.DataFrame:
        return self._df


class _StubCon:
    """Stands in for the ibis connection: returns a table from ``read_csv``."""

    def __init__(self, result: pd.DataFrame):
        self._result = result
        self.calls: list[tuple[str, dict]] = []

    def read_csv(self, uri: str, **kwargs):
        self.calls.append((uri, kwargs))
        return _StubTable(self._result)


def test_read_csv_via_ibis_returns_none_for_a_missing_object_without_reading():
    con = _StubCon(pd.DataFrame())

    assert read_csv_via_ibis(con, FakeS3(), "bkt", "p/s1/annotations.csv") is None
    assert con.calls == []
