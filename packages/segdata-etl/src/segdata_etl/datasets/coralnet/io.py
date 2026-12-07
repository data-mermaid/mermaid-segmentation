"""Low-level I/O helpers for the CoralNet dataset build.

Centralises boto3 client construction (with adaptive retries), S3 CSV reads via
ibis-on-duckdb-httpfs, deterministic parquet writes and version-tag generation, so the
annotations / images / resize / manifest modules stay pure data-flow code.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from segdata_spec.s3 import exists

# Returns None when the object is missing, and raises on other errors so the caller can record them.
CsvReader = Callable[[str, str], "pd.DataFrame | None"]


def make_ibis_connection() -> Any:
    """Open a fresh DuckDB-backed ibis connection with S3 httpfs configured.

    DuckDB connections are not thread-safe, so call this once per worker thread. The AWS credential
    chain discovers SSO, IAM-role and environment credentials.
    """
    import ibis

    con = ibis.duckdb.connect()
    con.raw_sql("INSTALL httpfs; LOAD httpfs;")
    con.raw_sql("CREATE OR REPLACE SECRET s3 (TYPE S3, PROVIDER CREDENTIAL_CHAIN)")
    return con


def read_csv_via_ibis(con: Any, client: Any, bucket: str, key: str) -> pd.DataFrame | None:
    """Read a CSV from S3 through ibis + DuckDB httpfs into a pandas DataFrame.

    CoralNet CSVs are messy, so several DuckDB defaults are overridden:
    - ``null_padding=True``: ragged rows (fewer columns than header) parse cleanly.
    - ``all_varchar=True``: prevents type-inference failures on columns with mixed types
      (e.g. "YS-D2" in a column DuckDB would otherwise infer as BIGINT).
    - ``quote='"'``: forces double-quote recognition so commas inside quoted free-text fields
      (e.g. ``"Sheltered fringing reef, steep"``) don't split into extra columns.

    Downstream stages select and cast only the columns they need.

    Args:
        con: An ibis DuckDB connection from :func:`make_ibis_connection`.
        client: A boto3 S3 client; a HEAD on the key decides whether the object is missing.
        bucket: S3 bucket name.
        key: Object key of the CSV.

    Returns:
        The CSV as a DataFrame of strings, or ``None`` if the object is missing.

    Raises:
        botocore.exceptions.ClientError: The HEAD failed for a reason other than a missing key.
    """
    if not exists(client, bucket, key):
        return None
    table = con.read_csv(f"s3://{bucket}/{key}", null_padding=True, all_varchar=True, quote='"')
    return table.execute()


def make_csv_reader_ibis(con: Any, client: Any) -> CsvReader:
    """Build a :data:`CsvReader` closure over an ibis connection and the client that checks keys."""

    def _reader(bucket: str, key: str) -> pd.DataFrame | None:
        return read_csv_via_ibis(con, client, bucket, key)

    return _reader


def write_parquet_deterministic(
    df: pd.DataFrame,
    output_path: str | Path,
    schema: pa.Schema,
    primary_key: tuple[str, ...],
) -> None:
    """Write ``df`` to a parquet file with deterministic, content-addressable bytes.

    Sorts rows by ``primary_key``, casts every column to the declared pyarrow type, and writes with
    stable parquet settings (zstd-3, no statistics, no ``created_by`` metadata).

    Args:
        df: Frame holding at least the columns of ``schema``.
        output_path: Destination file; parent directories are created.
        schema: Declared output schema.
        primary_key: Columns the rows are sorted by.
    """
    df = df.sort_values(list(primary_key), kind="mergesort").reset_index(drop=True)
    df = df[[field.name for field in schema]]
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
    table = table.replace_schema_metadata({})
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        output_path,
        compression="zstd",
        compression_level=3,
        use_dictionary=True,
        write_statistics=False,
        data_page_size=1 << 20,
    )


def _git_short_sha() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return result.stdout.strip()


def compute_version_tag(override: str | None = None) -> str:
    """Return a version tag of the form ``YYYYMMDD_<sha>`` or ``YYYYMMDD_nogit``.

    Args:
        override: Returned unchanged when given.

    Returns:
        ``override`` when set; otherwise the current UTC date plus ``git rev-parse --short HEAD``,
        or ``YYYYMMDD_nogit`` when git is unavailable.
    """
    if override:
        return override
    today = datetime.now(UTC).strftime("%Y%m%d")
    sha = _git_short_sha()
    return f"{today}_{sha}" if sha else f"{today}_nogit"
