from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest

from segdata_etl.ingest import pacific_labeled_corals as plc

from .raw_trees import (
    PACIFIC_EVAL_ANN,
    PACIFIC_REF_ANN,
    PACIFIC_SITES,
    write_jpg,
    write_pacific_subset,
    write_pacific_tree,
)

B = "bkt"
P = "ds"


def _args(data_dir: Path, **overrides) -> argparse.Namespace:
    values = {
        "bucket": B,
        "prefix": P,
        "workers": 2,
        "dry_run": False,
        "skip_existing_s3": True,
        "overwrite": False,
        "data_dir": data_dir,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _parquet(fake_s3) -> pd.DataFrame:
    body = fake_s3.objects[(B, f"{P}/pacific_labeled_corals_annotations.parquet")]
    return pq.read_table(io.BytesIO(body)).to_pandas()


def test_pa1_three_sites_publish_parquet_images_classes_and_manifest(tmp_path, fake_s3):
    root = write_pacific_tree(tmp_path / "raw")
    fake_s3.put(B, f"{P}/images/heron_reef/evaluation/img1.JPG", b"already-there")

    assert plc.run(_args(root), fake_s3) == 0

    df = _parquet(fake_s3)
    assert list(df.columns) == [
        "site",
        "subset",
        "raw_imageid",
        "image_id",
        "image_ext",
        "row",
        "col",
        "archived",
        "host",
        "visitor1",
        "visitor2",
        "visitor3",
        "visitor4",
        "visitor5",
    ]
    assert len(df) == 6
    first = df.iloc[0]
    assert (first["site"], first["subset"], first["image_id"], first["image_ext"]) == (
        "heron_reef",
        "evaluation",
        "img1",
        ".JPG",
    )
    assert (first["archived"], first["host"], first["visitor1"]) == ("Sand", "Acropora", "Turf")
    assert pd.isna(first["visitor2"])
    ref = df[(df["site"] == "heron_reef") & (df["subset"] == "reference")].iloc[0]
    assert ref["archived"] == "Sand" and pd.isna(ref["host"]) and pd.isna(ref["visitor5"])
    assert df["raw_imageid"].dtype == "int64"
    assert df["row"].dtype == "int64" and df["col"].dtype == "int64"

    assert sorted(k for (_, k) in fake_s3.objects if k.startswith(f"{P}/images/")) == [
        f"{P}/images/{site}/{subset}/img1.JPG"
        for site in PACIFIC_SITES
        for subset in ("evaluation", "reference")
    ]
    classes = json.loads(fake_s3.objects[(B, f"{P}/classes.json")])
    assert classes == {"unlabeled": 0, "Acropora": 1, "Sand": 2, "Turf": 3}
    assert (B, f"{P}/colors.json") in fake_s3.objects
    manifest = json.loads(fake_s3.objects[(B, f"{P}/manifest.json")])
    assert manifest["dataset_name"] == "pacific_labeled_corals"
    assert manifest["source"]["license"] == "CC0 1.0 (Dryad)"
    assert manifest["ingestion"] == {
        "dropped": {"annotations_unknown_archived": 0, "annotations_unmapped_imageid": 0},
        "images_uploaded": 5,
        "details": {"excluded_sites": ["moorea"]},
    }
    assert (
        manifest["s3"]["image_key_template"]
        == f"{P}/images/{{site}}/{{subset}}/{{image_id}}{{image_ext}}"
    )


def test_pa2_undecodable_image_raises_and_writes_nothing(tmp_path, fake_s3):
    root = write_pacific_tree(tmp_path / "raw")
    write_jpg(root / "nanwan_bay" / "evaluation" / "imgs" / "img1.JPG", valid=False)

    with pytest.raises(RuntimeError, match="img1.JPG"):
        plc.run(_args(root), fake_s3)

    assert fake_s3.objects == {}


def test_pa3_differing_labelmaps_raise_value_error(tmp_path, fake_s3):
    root = write_pacific_tree(tmp_path / "raw")
    (root / "nanwan_bay" / "labelmap.txt").write_text("labelid,name\n1,Sand\n2,Coral\n")

    with pytest.raises(ValueError, match="nanwan_bay"):
        plc.run(_args(root), fake_s3)


def test_pa4_unknown_archived_id_drops_row_and_empty_visitor_is_na(tmp_path, fake_s3, caplog):
    root = write_pacific_tree(tmp_path / "raw")
    ann = PACIFIC_EVAL_ANN + "1,1,1,99,,,,,,\n1,2,2,1,,,,,,\n"
    write_pacific_subset(root, "heron_reef", "evaluation", annotations=ann)

    with caplog.at_level("WARNING"):
        plc.run(_args(root), fake_s3)

    df = _parquet(fake_s3)
    kept = df[(df["site"] == "heron_reef") & (df["subset"] == "evaluation")]
    assert kept[["row", "col"]].to_numpy().tolist() == [[2, 2]]
    assert kept.iloc[0]["archived"] == "Sand"
    assert pd.isna(kept.iloc[0]["visitor1"])
    ingestion = json.loads(fake_s3.objects[(B, f"{P}/manifest.json")])["ingestion"]
    assert ingestion["dropped"] == {
        "annotations_unknown_archived": 1,
        "annotations_unmapped_imageid": 0,
    }
    assert "unknown archived" in caplog.text


def test_pa4_unknown_visitor_id_raises(tmp_path, fake_s3):
    root = write_pacific_tree(tmp_path / "raw")
    ann = PACIFIC_EVAL_ANN + "1,2,2,1,,99,,,,\n"
    write_pacific_subset(root, "heron_reef", "evaluation", annotations=ann)

    with pytest.raises(ValueError, match="label id 99 is not in the label map"):
        plc.run(_args(root), fake_s3)


def test_pa5_image_column_is_accepted(tmp_path, fake_s3):
    root = write_pacific_tree(tmp_path / "raw")
    write_pacific_subset(root, "heron_reef", "reference", imagemap="imageid,image\n1,img1.JPG\n")
    plc.run(_args(root), fake_s3)
    assert f"{P}/images/heron_reef/reference/img1.JPG" in {k for (_, k) in fake_s3.objects}


def test_pa5_imagemap_without_filename_column_raises(tmp_path, fake_s3):
    root = write_pacific_tree(tmp_path / "raw")
    write_pacific_subset(root, "heron_reef", "reference", imagemap="imageid,other\n1,img1.JPG\n")

    with pytest.raises(KeyError, match="image"):
        plc.run(_args(root), fake_s3)


@pytest.mark.parametrize("missing", ["heron_reef"])
def test_pa6_missing_site_or_subset_directory_raises(tmp_path, fake_s3, missing):
    import shutil

    root = write_pacific_tree(tmp_path / "raw")
    shutil.rmtree(root / missing)

    with pytest.raises(FileNotFoundError):
        plc.run(_args(root), fake_s3)


def test_pa7_annotation_for_unmapped_imageid_is_skipped(tmp_path, fake_s3, caplog):
    root = write_pacific_tree(tmp_path / "raw")
    ann = PACIFIC_REF_ANN + "1,10,20,1\n5,1,1,1\n"
    write_pacific_subset(root, "line_islands", "reference", annotations=ann)

    with caplog.at_level("WARNING"):
        plc.run(_args(root), fake_s3)

    df = _parquet(fake_s3)
    sub = df[(df["site"] == "line_islands") & (df["subset"] == "reference")]
    assert sub["raw_imageid"].tolist() == [1]
    ingestion = json.loads(fake_s3.objects[(B, f"{P}/manifest.json")])["ingestion"]
    assert ingestion["dropped"] == {
        "annotations_unknown_archived": 0,
        "annotations_unmapped_imageid": 1,
    }
    assert "unmapped imageid" in caplog.text


def test_existing_manifest_without_overwrite_raises_before_any_write(tmp_path, fake_s3):
    root = write_pacific_tree(tmp_path / "raw")
    fake_s3.put(B, f"{P}/manifest.json", b"{}")

    with pytest.raises(FileExistsError):
        plc.run(_args(root), fake_s3)

    assert list(fake_s3.objects) == [(B, f"{P}/manifest.json")]
