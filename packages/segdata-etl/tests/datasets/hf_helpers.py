"""Fixtures for the Hugging Face dense ingests: tiny parquet shards in place of the hub."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from segdata_etl import catalog_datasets
from segdata_etl.datasets import hf_dense
from segdata_etl.label_maps import curated

IMAGE_STRUCT = pa.struct([("bytes", pa.binary()), ("path", pa.string())])


def image_col(blobs: list[bytes]) -> pa.Array:
    """An HF ``Image`` column: one ``{bytes, path}`` struct per blob."""
    return pa.array([{"bytes": b, "path": None} for b in blobs], type=IMAGE_STRUCT)


def mask_png(pixels: list[int], width: int, height: int) -> bytes:
    """A single-channel PNG whose row-major pixel values are ``pixels``."""
    image = Image.new("L", (width, height))
    image.putdata(pixels)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def write_shard(path: Path, columns: dict[str, pa.Array]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path)
    return path


class FakeHub:
    """Maps repo file names to local files and records what the build asked for."""

    def __init__(self, files: dict[str, Path]):
        self.files = files
        self.listed: list[tuple[str, str]] = []
        self.downloaded: list[tuple[str, str, str]] = []

    def list_repo_files(self, repo: str, revision: str) -> list[str]:
        self.listed.append((repo, revision))
        return sorted(self.files)

    def download(self, repo: str, filename: str, repo_type: str, revision: str) -> str:
        assert repo_type == "dataset"
        self.downloaded.append((repo, filename, revision))
        return str(self.files[filename])


def install_hub(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    vocabulary: tuple[str, Any],
    curated_csv: tuple[str, str],
    shards: dict[str, dict[str, pa.Array]],
) -> FakeHub:
    """Point the ingest at fixture shards, a vocabulary file and a curated CSV."""
    hub_dir = tmp_path / "hub"
    files = {name: write_shard(hub_dir / name, cols) for name, cols in shards.items()}
    vocab_name, vocab = vocabulary
    (hub_dir / vocab_name).write_text(json.dumps(vocab))
    files[vocab_name] = hub_dir / vocab_name
    hub = FakeHub(files)
    monkeypatch.setattr(hf_dense, "list_repo_files", hub.list_repo_files)
    monkeypatch.setattr(catalog_datasets, "hf_hub_download", hub.download)
    curated_dir = tmp_path / "curated"
    curated_dir.mkdir()
    (curated_dir / f"{curated_csv[0]}.csv").write_text(curated_csv[1])
    # The packaged curated directory resolves to the fixture CSV; the recorded path stays packaged.
    monkeypatch.setattr(curated, "_directory", lambda _root: curated_dir)
    return hub
