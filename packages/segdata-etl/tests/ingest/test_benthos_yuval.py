from __future__ import annotations

import importlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
from kedro_run import run_pipeline
from PIL import Image

from segdata_etl.common import images
from segdata_etl.common.release import INGEST_BUCKET, ingest_prefix
from segdata_etl.ingest import benthos_yuval

from .raw_trees import rgb, save_png, write_benthos_raw

B = INGEST_BUCKET
P = ingest_prefix("benthos_yuval")
# RS24 uses the default dictionary, CR_DoubleWreck the alt one; ids differ per variant.


@pytest.fixture(autouse=True)
def _catalog_client(monkeypatch: pytest.MonkeyPatch, fake_s3) -> None:
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: fake_s3)


def _run(tmp_path: Path, data_dir: Path, **params: Any) -> None:
    """Run ``benthos_yuval_raw_ingest`` on ``data_dir``, tiling under ``tmp_path/work``."""
    run_pipeline(
        "benthos_yuval_raw_ingest",
        {"data_dir": str(data_dir), "workdir": str(tmp_path / "work"), "workers": 2, **params},
    )


def _parquet(fake_s3) -> pd.DataFrame:
    body = fake_s3.objects[(B, f"{P}/benthos_yuval_annotations.parquet")]
    return pq.read_table(io.BytesIO(body)).to_pandas()


def _png(fake_s3, key: str) -> Image.Image:
    return Image.open(io.BytesIO(fake_s3.objects[(B, key)]))


def test_be1_wide_mosaic_tiles_into_full_and_remainder_tile(tmp_path, fake_s3):
    mask = np.full((2, 2049), 1, dtype=np.uint8)
    root = write_benthos_raw(tmp_path / "raw", rs24_mask=mask)

    _run(tmp_path, root)

    rs24_keys = {k for (_, k) in fake_s3.objects if "/RS24/" in k}
    assert rs24_keys == {
        f"{P}/images/RS24/0_0.png",
        f"{P}/images/RS24/0_2048.png",
        f"{P}/labels/RS24/0_0.png",
        f"{P}/labels/RS24/0_2048.png",
    }
    ingestion = json.loads(fake_s3.objects[(B, f"{P}/manifest.json")])["ingestion"]
    assert ingestion["dropped"] == {}
    assert ingestion["details"]["num_tiles"] == {"RS24": 2, "CR_DoubleWreck": 1}
    assert (
        ingestion["details"]["label_key_template"]
        == "external_validation_datasets/benthos_yuval/labels/{site}/{image_id}.png"
    )
    assert ingestion["images_uploaded"] == 3
    assert ingestion["details"]["labels_uploaded"] == 3
    assert _png(fake_s3, f"{P}/images/RS24/0_0.png").size == (2048, 2)
    assert _png(fake_s3, f"{P}/images/RS24/0_2048.png").size == (1, 2)
    assert _png(fake_s3, f"{P}/labels/RS24/0_0.png").mode == "L"


def test_be2_raw_ids_map_to_global_ids_and_unknown_to_zero(tmp_path, fake_s3):
    # classes.json: unlabeled 0, Algae 1, Coral 2, Sand 3. Raw 9 is in no dictionary.
    mask = np.array([[1, 2, 9, 0]], dtype=np.uint8)
    dw = np.array([[5, 6]], dtype=np.uint8)
    root = write_benthos_raw(tmp_path / "raw", rs24_mask=mask, dw_mask=dw)

    _run(tmp_path, root)

    assert json.loads(fake_s3.objects[(B, f"{P}/classes.json")]) == {
        "unlabeled": 0,
        "Algae": 1,
        "Coral": 2,
        "Sand": 3,
    }
    rs24 = np.asarray(_png(fake_s3, f"{P}/labels/RS24/0_0.png"))
    assert rs24.tolist() == [[2, 3, 0, 0]]
    cr = np.asarray(_png(fake_s3, f"{P}/labels/CR_DoubleWreck/0_0.png"))
    assert cr.tolist() == [[2, 1]]


def test_be3_mismatched_image_and_mask_sizes_raise(tmp_path, fake_s3):
    mask = np.full((4, 6), 1, dtype=np.uint8)
    root = write_benthos_raw(tmp_path / "raw", rs24_mask=mask, rs24_image=rgb(5, 3))

    with pytest.raises(ValueError, match="RS24"):
        _run(tmp_path, root)


def test_be3_rgb_mask_raises(tmp_path, fake_s3):
    root = write_benthos_raw(tmp_path / "raw", rs24_mask=np.ones((2, 2), dtype=np.uint8))
    save_png(root / "ManualRS24.png", rgb(2, 2))

    with pytest.raises(ValueError, match="not single-channel"):
        _run(tmp_path, root)


def test_be4_missing_required_file_is_named(tmp_path, fake_s3):
    root = write_benthos_raw(tmp_path / "raw", rs24_mask=np.ones((2, 2), dtype=np.uint8))
    (root / "ManualDW.png").unlink()

    with pytest.raises(FileNotFoundError, match="ManualDW.png"):
        _run(tmp_path, root)


def test_be5_parquet_has_one_row_per_tile_and_present_class(tmp_path, fake_s3):
    mask = np.array([[1, 2, 0]], dtype=np.uint8)
    dw = np.full((1, 2), 5, dtype=np.uint8)
    root = write_benthos_raw(tmp_path / "raw", rs24_mask=mask, dw_mask=dw)

    _run(tmp_path, root)

    df = _parquet(fake_s3)
    assert list(df.columns) == [
        "site",
        "image_id",
        "source_label_name",
        "tile_height",
        "tile_width",
    ]
    assert df["tile_height"].dtype == np.int32
    assert df["tile_width"].dtype == np.int32
    assert df.to_numpy().tolist() == [
        ["CR_DoubleWreck", "0_0", "Coral", 1, 2],
        ["RS24", "0_0", "Coral", 1, 3],
        ["RS24", "0_0", "Sand", 1, 3],
        ["RS24", "0_0", "unlabeled", 1, 3],
    ]


def test_overwrite_replaces_stale_label_tiles_but_not_stale_images(tmp_path, fake_s3):
    root = write_benthos_raw(tmp_path / "raw", rs24_mask=np.ones((2, 2), dtype=np.uint8))
    fake_s3.put(B, f"{P}/labels/RS24/0_0.png", b"stale")
    fake_s3.put(B, f"{P}/images/RS24/0_0.png", b"stale")

    _run(tmp_path, root, overwrite=True)

    ingestion = json.loads(fake_s3.objects[(B, f"{P}/manifest.json")])["ingestion"]
    assert ingestion["images_uploaded"] == 1
    assert ingestion["details"]["labels_uploaded"] == 2
    assert fake_s3.objects[(B, f"{P}/labels/RS24/0_0.png")] != b"stale"
    assert fake_s3.objects[(B, f"{P}/images/RS24/0_0.png")] == b"stale"


def test_run_lifts_pixel_limit_only_while_decoding_mosaics(tmp_path, fake_s3, monkeypatch):
    # A 1-pixel limit makes any mosaic a decompression bomb unless the limit is lifted.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1)
    root = write_benthos_raw(tmp_path / "raw", rs24_mask=np.full((2, 2), 1, dtype=np.uint8))

    _run(tmp_path, root)
    assert Image.MAX_IMAGE_PIXELS == 1


@pytest.mark.parametrize("module", [benthos_yuval, images])
def test_importing_a_module_leaves_pixel_limit_unchanged(module, monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 12345)

    importlib.reload(module)

    assert Image.MAX_IMAGE_PIXELS == 12345
