"""Fixtures for the Hugging Face dense builds: tiny parquet shards in place of the hub."""

from __future__ import annotations

import io
import json
from functools import partial
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from segdata_etl.datasets import hf_dense
from segdata_etl.label_maps.curated import curated_source, load_curated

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


class FakeHub:
    """Maps repo file names to local files and records the revisions the build asked for."""

    def __init__(self, files: dict[str, Path]):
        self.files = files
        self.revisions: set[str] = set()

    def list_repo_files(self, repo: str, revision: str) -> list[str]:
        self.revisions.add(revision)
        return sorted(self.files)

    def download(self, repo: str, filename: str, repo_type: str, revision: str) -> str:
        assert repo_type == "dataset"
        self.revisions.add(revision)
        return str(self.files[filename])


def install_hub(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    dataset: str,
    vocabulary: tuple[str, Any],
    curated_csv: str,
    shards: dict[str, dict[str, pa.Array]],
) -> FakeHub:
    """Point the build at fixture shards, a vocabulary file and a curated CSV of ``dataset``."""
    hub_dir = tmp_path / "hub"
    files = {}
    for name, columns in shards.items():
        files[name] = hub_dir / name
        files[name].parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table(columns), files[name])
    vocab_name, vocab = vocabulary
    files[vocab_name] = hub_dir / vocab_name
    files[vocab_name].write_text(json.dumps(vocab))
    hub = FakeHub(files)
    monkeypatch.setattr(hf_dense, "_list_repo_files", hub.list_repo_files)
    monkeypatch.setattr(hf_dense, "hf_hub_download", hub.download)
    curated_dir = tmp_path / "curated"
    curated_dir.mkdir()
    (curated_dir / f"{dataset}.csv").write_text(curated_csv)
    monkeypatch.setattr(hf_dense, "load_curated", partial(load_curated, root=curated_dir))
    monkeypatch.setattr(hf_dense, "curated_source", partial(curated_source, root=curated_dir))
    return hub
