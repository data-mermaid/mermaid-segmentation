"""Tests for ``segdata pool ingest ucsd_mosaics``: site parts, id policy and the CC BY-NC 4.0 license."""

from __future__ import annotations

import json
from typing import Any

import pyarrow as pa
import pytest
from s3_fake import FakeS3

from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState

from .conftest import Staged, ingest_args, jpeg, make_repo, publish_fixture_taxonomy, stage_pool
from .hf_helpers import image_col, install_hub, mask_png

CSV = "label_id,name,mermaid_benthic_attribute\n1,Acropora (branching),acropora\n2,Fungia,\n"
CLASSES = [
    {
        "id": 1,
        "raw_legend_id": 0,
        "name": "Acropora (branching)",
        "description": "",
        "color_rgb": [],
    },
    {"id": 2, "raw_legend_id": 1, "name": "Fungia", "description": "", "color_rgb": []},
]
DATASET = "ucsd_mosaics"
IMG = jpeg(2, 2)
MASK = mask_png([0, 1, 2, 2], 2, 2)


def shard(site: str, filenames: list[str], original_split: str = "train") -> dict[str, Any]:
    n = len(filenames)
    return {
        "image": image_col([IMG] * n),
        "label": image_col([MASK] * n),
        "filename": pa.array(filenames),
        "site": pa.array([site] * n),
        "original_split": pa.array([original_split] * n),
    }


def install(monkeypatch, tmp_path, shards):
    """Install the fixture hub; return it."""
    return install_hub(
        monkeypatch,
        tmp_path,
        vocabulary=("classes.json", CLASSES),
        curated_csv=(DATASET, CSV),
        shards=shards,
    )


def ingest(monkeypatch, tmp_path, shards) -> Staged:
    """Run ``pool ingest ucsd_mosaics`` over ``shards``; return what it staged."""
    repo = make_repo(tmp_path, monkeypatch)
    install(monkeypatch, tmp_path, shards)
    return stage_pool(DATASET, FakeS3(), repo, tmp_path)


def images(staged: Staged) -> dict[str, dict[str, Any]]:
    return {r["image_id"]: r for r in staged.rows("images")}


def test_site_becomes_a_lowercase_group_with_original_case_in_attrs(monkeypatch, tmp_path):
    shards = {"data/palwave13-00000-of-00001.parquet": shard("PALWave13", ["tile_1.jpg"], "test")}

    staged = ingest(monkeypatch, tmp_path, shards)

    assert list(staged.parts) == ["palwave13"]
    row = images(staged)["tile_1"]
    assert row["group"] == "palwave13"
    assert row["key"] == "palwave13/tile_1.jpg"
    assert row["mask_key"] == "palwave13/tile_1_label.png"
    assert row["source_name"] == "tile_1.jpg"
    assert json.loads(row["attrs"]) == {"original_split": "test", "site": "PALWave13"}
    source = staged.parts["palwave13"].ingest.source
    assert source.uri == "hf://datasets/josauder/UCSD-mosaics-mirror"
    assert source.revision == "6a6483841f8ee20bd7d8ee2aa760f10d1e9db704"
    assert source.license is not None
    assert "NonCommercial" in source.license
    staged_image = staged.stage / DATASET_BUCKET / "images/ucsd_mosaics/palwave13/tile_1.jpg"
    assert staged_image.read_bytes() == IMG


def test_stems_shared_across_sites_make_every_image_id_group_qualified(
    monkeypatch, tmp_path, caplog
):
    shards = {
        "data/fr3-00000-of-00001.parquet": shard("FR3", ["tile_1.jpg", "only_fr3.jpg"]),
        "data/fr5-00000-of-00001.parquet": shard("FR5", ["tile_1.jpg"]),
    }

    with caplog.at_level("INFO"):
        staged = ingest(monkeypatch, tmp_path, shards)

    assert list(staged.parts) == ["fr3", "fr5"]
    rows = images(staged)
    assert set(rows) == {"fr3/tile_1", "fr3/only_fr3", "fr5/tile_1"}
    assert rows["fr5/tile_1"]["key"] == "fr5/tile_1.jpg"
    assert "group-qualified" in caplog.text


def test_unique_stems_are_the_image_ids(monkeypatch, tmp_path):
    shards = {
        "data/fr3-00000-of-00001.parquet": shard("FR3", ["a.jpg"]),
        "data/fr5-00000-of-00001.parquet": shard("FR5", ["b.jpg"]),
    }

    staged = ingest(monkeypatch, tmp_path, shards)

    assert set(images(staged)) == {"a", "b"}


def test_stem_repeated_within_one_site_raises_naming_the_pair_before_any_image_is_staged(
    monkeypatch, tmp_path
):
    shards = {"data/palwave13-00000-of-00001.parquet": shard("PALWave13", ["a.jpg", "sub/a.jpg"])}

    with pytest.raises(ValueError, match=r"palwave13.*a"):
        ingest(monkeypatch, tmp_path, shards)

    stage = tmp_path / "stage"
    assert not stage.exists() or not [f for f in stage.rglob("*") if f.is_file()]


def test_sites_differing_only_by_case_raise_naming_both_before_any_image_is_staged(
    monkeypatch, tmp_path
):
    shards = {
        "data/fr5-00000-of-00002.parquet": shard("FR5", ["a.jpg"]),
        "data/fr5-00001-of-00002.parquet": shard("fr5", ["b.jpg"]),
    }

    with pytest.raises(ValueError, match=r"\['FR5', 'fr5'\]"):
        ingest(monkeypatch, tmp_path, shards)

    stage = tmp_path / "stage"
    assert not stage.exists() or not [f for f in stage.rglob("*") if f.is_file()]


def test_dirty_git_refuses_before_any_shard_download(monkeypatch, tmp_path):
    repo = make_repo(tmp_path, monkeypatch)
    hub = install(
        monkeypatch,
        tmp_path,
        {"data/palwave13-00000-of-00001.parquet": shard("PALWave13", ["a.jpg"])},
    )
    s3 = FakeS3()
    args = ingest_args(DATASET, tmp_path / "stage", publish_fixture_taxonomy(s3, repo))
    dirty = GitState(sha="abcdef1234567", dirty=True, pushed=True)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _: dirty)

    with pytest.raises(PublishRefused, match="uncommitted"):
        args.run(args, s3)

    assert hub.downloaded == []
