"""S3 CSV reads for the CoralNet dataset build: boto3 fetches the bytes, ibis-on-DuckDB parses them."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from typing import Any

import pandas as pd

from segdata_spec.s3 import exists

# Returns None when the object is missing, and raises on other errors so the caller can record them.
CsvReader = Callable[[str, str], "pd.DataFrame | None"]


def make_ibis_connection() -> Any:
    """Open a fresh DuckDB-backed ibis connection.

    DuckDB connections are not thread-safe, so call this once per worker thread.
    """
    import ibis

    return ibis.duckdb.connect()


def read_csv_via_ibis(con: Any, client: Any, bucket: str, key: str) -> pd.DataFrame | None:
    """Fetch a CSV from S3 with ``client`` and parse it through ibis + DuckDB into a DataFrame.

    CoralNet CSVs are messy, so several DuckDB defaults are overridden:
    - ``null_padding=True``: ragged rows (fewer columns than header) parse cleanly.
    - ``all_varchar=True``: prevents type-inference failures on columns with mixed types
      (e.g. "YS-D2" in a column DuckDB would otherwise infer as BIGINT).
    - ``quote='"'``: forces double-quote recognition so commas inside quoted free-text fields
      (e.g. ``"Sheltered fringing reef, steep"``) don't split into extra columns.
    - ``parallel=False``: DuckDB's parallel scanner refuses ``null_padding`` on a file with a
      quoted field spanning lines, such as a multi-line ``Comments`` value.

    DuckDB parses a local copy: with ``parallel=False``, DuckDB 2.0 reading S3 through httpfs
    dumps core when several threads' connections read at once.

    Downstream stages select and cast only the columns they need.

    Args:
        con: An ibis DuckDB connection from :func:`make_ibis_connection`.
        client: A boto3 S3 client; a HEAD on the key decides whether the object is missing, and
            a GET fetches it.
        bucket: S3 bucket name.
        key: Object key of the CSV.

    Returns:
        The CSV as a DataFrame of strings, or ``None`` if the object is missing.

    Raises:
        botocore.exceptions.ClientError: The HEAD failed for a reason other than a missing key,
            or the GET failed.
    """
    if not exists(client, bucket, key):
        return None
    with tempfile.NamedTemporaryFile(suffix=".csv") as local:
        local.write(client.get_object(Bucket=bucket, Key=key)["Body"].read())
        local.flush()
        table = con.read_csv(
            local.name, null_padding=True, all_varchar=True, quote='"', parallel=False
        )
        return table.execute()


def make_csv_reader_ibis(con: Any, client: Any) -> CsvReader:
    """Build a :data:`CsvReader` closure over an ibis connection and the client that fetches keys."""

    def _reader(bucket: str, key: str) -> pd.DataFrame | None:
        return read_csv_via_ibis(con, client, bucket, key)

    return _reader
