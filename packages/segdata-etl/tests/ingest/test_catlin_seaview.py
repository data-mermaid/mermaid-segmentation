from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import pytest
from kedro_run import run_pipeline

from segdata_etl.common.release import INGEST_BUCKET, ingest_prefix

from .raw_trees import CATLIN_CSV_HEADER, jpg_bytes, write_catlin_tree

B = INGEST_BUCKET
P = ingest_prefix("catlin_seaview")


@pytest.fixture(autouse=True)
def _catalog_client(monkeypatch: pytest.MonkeyPatch, fake_s3) -> None:
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: fake_s3)


def _run(data_dir: Path, **params: Any) -> None:
    """Run ``catlin_seaview_raw_ingest`` on ``data_dir``."""
    run_pipeline("catlin_seaview_raw_ingest", {"data_dir": str(data_dir), "workers": 2, **params})


def _parquet(fake_s3) -> pd.DataFrame:
    body = fake_s3.objects[(B, f"{P}/catlin_seaview_annotations.parquet")]
    return pq.read_table(io.BytesIO(body)).to_pandas()


def _json(fake_s3, name: str):
    return json.loads(fake_s3.objects[(B, f"{P}/{name}")])


def _image_keys(fake_s3) -> list[str]:
    return sorted(k for (_, k) in fake_s3.objects if k.startswith(f"{P}/images/"))


def test_ca1_two_regions_publish_parquet_images_and_classes(tmp_path, fake_s3):
    jpg = jpg_bytes(64)
    root = write_catlin_tree(
        tmp_path / "raw",
        {
            "ATL": f"{CATLIN_CSV_HEADER}\n1,10.6,3.4,Sand\n1,20,30,Coral\n2,5,6,Sand\n",
            "PAC_AUS": f"{CATLIN_CSV_HEADER}\n7,1,2,Algae\n",
        },
        {"ATL/1": jpg, "ATL/2": jpg, "PAC_AUS/7": jpg},
    )

    _run(root)

    df = _parquet(fake_s3)
    assert list(df.columns) == ["region", "image_id", "row", "col", "source_label_name"]
    assert df.to_dict("records") == [
        {"region": "ATL", "image_id": "1", "row": 3, "col": 11, "source_label_name": "Sand"},
        {"region": "ATL", "image_id": "1", "row": 30, "col": 20, "source_label_name": "Coral"},
        {"region": "ATL", "image_id": "2", "row": 6, "col": 5, "source_label_name": "Sand"},
        {"region": "PAC_AUS", "image_id": "7", "row": 2, "col": 1, "source_label_name": "Algae"},
    ]
    assert [str(t) for t in df.dtypes] == ["object", "object", "int64", "int64", "object"]
    assert _image_keys(fake_s3) == [
        f"{P}/images/ATL/1.jpg",
        f"{P}/images/ATL/2.jpg",
        f"{P}/images/PAC_AUS/7.jpg",
    ]
    assert _json(fake_s3, "classes.json") == {"unlabeled": 0, "Algae": 1, "Coral": 2, "Sand": 3}
    manifest = _json(fake_s3, "manifest.json")
    assert manifest["source"]["citation"]
    assert manifest["source"]["raw_data_url"] == "http://data.qld.edu.au/public/Q1281"
    assert manifest["source"]["license"] == "CC BY-NC-SA 4.0"
    assert manifest["s3"]["image_key_template"] == f"{P}/images/{{region}}/{{image_id}}.jpg"
    assert manifest["ingestion"]["images_uploaded"] == 3
    assert manifest["ingestion"]["dropped"] == {"damaged_images": 0}
    assert manifest["ingestion"]["details"]["case_merged_labels"] == {}


def test_labels_differing_only_by_case_merge_across_regions(tmp_path, fake_s3):
    jpg = jpg_bytes(64)
    root = write_catlin_tree(
        tmp_path / "raw",
        {
            "ATL": f"{CATLIN_CSV_HEADER}\n1,1,1,Other Hard corals\n",
            "PAC_AUS": f"{CATLIN_CSV_HEADER}\n7,2,2,Other hard corals\n",
        },
        {"ATL/1": jpg, "PAC_AUS/7": jpg},
    )

    _run(root)

    assert _parquet(fake_s3)["source_label_name"].tolist() == ["Other Hard corals"] * 2
    assert _json(fake_s3, "classes.json") == {"unlabeled": 0, "Other Hard corals": 1}
    details = _json(fake_s3, "manifest.json")["ingestion"]["details"]
    assert details["case_merged_labels"] == {"Other hard corals": "Other Hard corals"}


def test_ca2_truncated_jpg_is_dropped_recorded_and_not_uploaded(tmp_path, fake_s3):
    jpg = jpg_bytes(64)
    root = write_catlin_tree(
        tmp_path / "raw",
        {"ATL": f"{CATLIN_CSV_HEADER}\n1,1,1,Sand\n2,2,2,Coral\n"},
        {"ATL/1": jpg, "ATL/2": jpg[: len(jpg) // 2]},
    )

    _run(root)

    assert _parquet(fake_s3)["image_id"].tolist() == ["1"]
    ingestion = _json(fake_s3, "manifest.json")["ingestion"]
    assert ingestion["dropped"] == {"damaged_images": 1}
    assert ingestion["details"]["damaged_images"]["ATL"] == ["2"]
    assert _image_keys(fake_s3) == [f"{P}/images/ATL/1.jpg"]
    assert _json(fake_s3, "classes.json") == {"unlabeled": 0, "Sand": 1}


@pytest.mark.parametrize(
    ("row", "error"),
    [
        (",2,2,Sand", ValueError),
        ("1,,3,Sand", ValueError),
        ("1,4,,Sand", ValueError),
        ("1,5,5,", ValueError),
        ("2.5,6,6,Sand", (TypeError, ValueError)),
    ],
    ids=["quadratid", "x", "y", "label_name", "fractional-quadratid"],
)
def test_ca3_a_row_with_a_nan_field_raises(tmp_path, fake_s3, row, error):
    root = write_catlin_tree(
        tmp_path / "raw",
        {"ATL": f"{CATLIN_CSV_HEADER}\n1,1,1,Sand\n{row}\n"},
        {"ATL/1": jpg_bytes(64)},
    )

    with pytest.raises(error):
        _run(root)


def test_ca4_missing_region_csv_raises_naming_it(tmp_path, fake_s3):
    root = write_catlin_tree(
        tmp_path / "raw",
        {"IND_CHA": f"{CATLIN_CSV_HEADER}\n3,1,1,Sand\n"},
        {"IND_CHA/3": jpg_bytes(64)},
    )
    (root / "tabular-data" / "annotations_ATL.csv").unlink()

    with pytest.raises(FileNotFoundError, match=r"annotations_ATL\.csv"):
        _run(root)


def test_ca5_csv_missing_required_column_raises_naming_it(tmp_path, fake_s3):
    root = write_catlin_tree(tmp_path / "raw", {"ATL": "quadratid,x,label_name\n1,1,Sand\n"}, {})

    with pytest.raises(ValueError, match=r"annotations_ATL\.csv.*\['y'\]"):
        _run(root)


def test_ca7_data_dir_without_tabular_data_raises(tmp_path, fake_s3):
    empty = tmp_path / "empty"
    empty.mkdir()

    with pytest.raises(FileNotFoundError, match="tabular-data"):
        _run(empty)


def test_region_unzipped_one_level_too_deep_raises_and_writes_nothing(tmp_path, fake_s3):
    root = write_catlin_tree(
        tmp_path / "raw",
        {"PAC_AUS": f"{CATLIN_CSV_HEADER}\n7,1,2,Algae\n"},
        {"PAC_AUS/PAC_AUS/7": jpg_bytes(64)},
    )

    with pytest.raises(FileNotFoundError, match=r"PAC_AUS.*<region>\.zip"):
        _run(root)

    assert list(fake_s3.objects) == []


def test_skip_existing_skips_present_images_and_false_reuploads(tmp_path, fake_s3):
    root = write_catlin_tree(
        tmp_path / "raw",
        {"ATL": f"{CATLIN_CSV_HEADER}\n1,1,1,Sand\n"},
        {"ATL/1": jpg_bytes(64)},
    )
    fake_s3.put(B, f"{P}/images/ATL/1.jpg", b"old")

    _run(root)
    assert fake_s3.objects[(B, f"{P}/images/ATL/1.jpg")] == b"old"

    _run(root, skip_existing=False, overwrite=True)
    assert fake_s3.objects[(B, f"{P}/images/ATL/1.jpg")] != b"old"


def test_stale_manifest_without_overwrite_raises_before_any_image_upload(tmp_path, fake_s3):
    root = write_catlin_tree(
        tmp_path / "raw",
        {"ATL": f"{CATLIN_CSV_HEADER}\n1,1,1,Sand\n"},
        {"ATL/1": jpg_bytes(64)},
    )
    fake_s3.put(B, f"{P}/manifest.json", b"old")

    with pytest.raises(FileExistsError, match="manifest.json.*overwrite=true"):
        _run(root)

    assert _image_keys(fake_s3) == []
    assert list(fake_s3.objects) == [(B, f"{P}/manifest.json")]
