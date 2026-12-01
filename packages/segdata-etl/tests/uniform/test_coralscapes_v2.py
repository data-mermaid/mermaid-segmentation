"""Tests for ``segdata build coralscapes_v2`` and the CLI wiring of both Hugging Face builds."""

from __future__ import annotations

import hashlib
import io
import json
import shlex
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from s3_fake import FakeS3, crc64nvme

from segdata_etl import cli
from segdata_etl.common.labels import load_taxonomy
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.taxonomy import taxonomy_pin

from .conftest import jpeg_bytes, png_bytes
from .hf_helpers import image_col, install_hub, mask_png, publish_taxonomy

SHA = "8a4567b2fbec14882e09aebff63a7a1ca5e24dca"
# Label 1 resolves in the fixture taxonomy, 2 has no target, 7 targets a name the taxonomy lacks and
# 9 is absent from the curated map.
CSV = "label_id,name,mermaid_benthic_attribute\n1,alpha,hard coral\n2,beta,\n7,gamma,unobtainium\n"
ID2LABEL = {"1": "alpha", "2": "beta", "7": "gamma", "9": "delta"}
# 4x3 mask: label 0 x5, label 2 x4, label 7 x3.
PIXELS = [0, 0, 0, 0, 0, 2, 2, 2, 2, 7, 7, 7]

IMG_A = jpeg_bytes(4, 3)
IMG_B = png_bytes(3, 2)
MASK = mask_png(PIXELS, 4, 3)
MASK_B = mask_png([1] * 6, 3, 2)


def shard(stems: list[str], images: list[bytes], masks: list[bytes], site: str = "s1"):
    return {
        "image": image_col(images),
        "label": image_col(masks),
        "instance_ids": image_col([b"INSTANCE-" + s.encode() for s in stems]),
        "stem": pa.array(stems),
        "site": pa.array([site] * len(stems)),
    }


def default_shards() -> dict[str, dict[str, Any]]:
    return {
        "instances/train-00000-of-00001.parquet": shard(["a1"], [IMG_A], [MASK]),
        "instances/validation-00000-of-00001.parquet": shard(["b1"], [IMG_B], [MASK_B], "s2"),
        "data/train-00000-of-00001.parquet": shard(["ignored"], [IMG_A], [MASK]),
    }


def build_staged(
    monkeypatch, tmp_path, *, shards=None, csv=CSV, extra=(), s3=None, stage_name="stage"
) -> tuple[Path, str]:
    """Stage a version; return it with the sha256 of the taxonomy manifest it pins.

    The fixture taxonomy is published into ``s3``, a fresh fake when not given.
    """
    hub = install_hub(
        monkeypatch,
        tmp_path,
        vocabulary=("id2label.json", ID2LABEL),
        curated_csv=("coralscapes_v2", csv),
        shards=shards or default_shards(),
    )
    s3 = s3 if s3 is not None else FakeS3()
    flags, sha = publish_taxonomy(s3, tmp_path)
    stage = tmp_path / stage_name
    args = cli.build_parser().parse_args(
        ["build", "coralscapes_v2", "--stage-dir", str(stage), *flags, *extra]
    )
    assert args.run(args, s3) == 0
    s3.calls.clear()
    assert {r for _, _, r in hub.downloaded} == {SHA}
    (version,) = (stage / DATASET_BUCKET / "datasets" / "coralscapes_v2").iterdir()
    return version, sha


def build(monkeypatch, tmp_path, **kwargs) -> Path:
    return build_staged(monkeypatch, tmp_path, **kwargs)[0]


def table(version: Path, name: str) -> list[dict[str, Any]]:
    return pq.read_table(version / name).to_pylist()


def images_root(version: Path) -> Path:
    return version.parents[2] / "images" / "coralscapes_v2"


def test_images_are_staged_byte_identical_with_row_fields_from_the_bytes(monkeypatch, tmp_path):
    version, sha = build_staged(monkeypatch, tmp_path)

    rows = {r["image_id"]: r for r in table(version, "images.parquet")}
    a = rows["a1"]
    assert (images_root(version) / "train" / "a1.jpg").read_bytes() == IMG_A
    assert (images_root(version) / "train" / "a1_label.png").read_bytes() == MASK
    assert a["key"] == "train/a1.jpg"
    assert a["mask_key"] == "train/a1_label.png"
    assert a["group"] == "train"
    assert a["source_name"] == "a1"
    assert json.loads(a["attrs"]) == {"hf_split": "train", "site": "s1"}
    assert (a["media_type"], a["width"], a["height"]) == ("image/jpeg", 4, 3)
    assert a["etag"] == hashlib.md5(IMG_A).hexdigest()  # noqa: S324
    assert (a["size"], a["crc64nvme"]) == (len(IMG_A), crc64nvme(IMG_A))
    assert a["mask_etag"] == hashlib.md5(MASK).hexdigest()  # noqa: S324
    assert (a["mask_size"], a["mask_crc64nvme"]) == (len(MASK), crc64nvme(MASK))
    assert a["source_fingerprint"] == hashlib.sha256(IMG_A).hexdigest()
    assert rows["b1"]["group"] == "validation"
    assert rows["b1"]["media_type"] == "image/png"
    assert set(rows) == {"a1", "b1"}
    manifest = json.loads((version / "manifest.json").read_bytes())
    assert manifest["kind"] == "dense"
    assert manifest["source"]["uri"] == "hf://datasets/josauder/coralscapesV2"
    assert manifest["source"]["revision"] == SHA
    assert manifest["source"]["license"]
    assert manifest["image_store"]["prefix"] == "images/coralscapes_v2/"
    assert manifest["etl"]["command"] == shlex.join(
        [
            "segdata",
            "build",
            "coralscapes_v2",
            "--stage-dir",
            str(version.parents[3]),
            "--revision",
            SHA,
            "--taxonomy-version",
            "20261101-1234567",
            "--taxonomy-manifest-sha256",
            sha,
        ]
    )


def test_recorded_command_with_a_spaced_stage_dir_parses_back_to_it(monkeypatch, tmp_path):
    version, _ = build_staged(monkeypatch, tmp_path, stage_name="my stage")

    command = json.loads((version / "manifest.json").read_bytes())["etl"]["command"]

    args = cli.build_parser().parse_args(shlex.split(command)[1:])
    assert args.stage_dir == tmp_path / "my stage"


def test_instance_ids_are_not_staged(monkeypatch, tmp_path):
    version = build(monkeypatch, tmp_path)

    staged = sorted(p.name for p in images_root(version).rglob("*") if p.is_file())
    assert staged == ["a1.jpg", "a1_label.png", "b1.png", "b1_label.png"]


def test_labels_join_the_curated_map_and_resolve_targets_in_the_taxonomy(monkeypatch, tmp_path):
    version = build(monkeypatch, tmp_path)

    labels = {r["label_id"]: r for r in table(version, "labels.parquet")}
    assert labels[1] == {
        "label_id": 1,
        "name": "alpha",
        "mermaid_benthic_attribute_id": "ba-hc",
        "mermaid_benthic_attribute": "Hard coral",
        "mermaid_growth_form": None,
        "mapping_source": "curated",
    }
    assert labels[2]["mermaid_benthic_attribute"] is None
    assert labels[2]["mermaid_benthic_attribute_id"] is None
    assert labels[9]["mermaid_benthic_attribute"] is None
    assert labels[9]["name"] == "delta"


def test_a_target_absent_from_the_taxonomy_keeps_its_curated_value_with_a_null_id(
    monkeypatch, tmp_path
):
    version = build(monkeypatch, tmp_path)

    labels = {r["label_id"]: r for r in table(version, "labels.parquet")}
    assert labels[7]["mermaid_benthic_attribute"] == "unobtainium"
    assert labels[7]["mermaid_benthic_attribute_id"] is None


def test_manifest_pins_the_taxonomy_and_records_the_label_mapping(monkeypatch, tmp_path):
    version, sha = build_staged(monkeypatch, tmp_path)

    manifest = json.loads((version / "manifest.json").read_bytes())
    assert manifest["taxonomy"] == {
        "name": "mermaid-benthic",
        "version": "20261101-1234567",
        "manifest_sha256": sha,
    }
    mapping = manifest["label_mapping"]
    assert {k: mapping[k] for k in ("source", "n_labels", "n_mapped", "n_unresolved")} == {
        "source": "curated",
        "n_labels": 4,
        "n_mapped": 2,
        "n_unresolved": 1,
    }
    assert mapping["sha256"] == hashlib.sha256(CSV.encode()).hexdigest()
    assert mapping["path"].endswith("curated/coralscapes_v2.csv")
    assert mapping["git_ref"] == "abcdef1234567"


def test_a_taxonomy_pin_cached_but_not_published_refuses_the_build(monkeypatch, tmp_path):
    install_hub(
        monkeypatch,
        tmp_path,
        vocabulary=("id2label.json", ID2LABEL),
        curated_csv=("coralscapes_v2", CSV),
        shards=default_shards(),
    )
    s3 = FakeS3()
    flags, sha = publish_taxonomy(s3, tmp_path)
    load_taxonomy(
        s3,
        DATASET_BUCKET,
        taxonomy_pin("20261101-1234567", sha),
        cache_dir=tmp_path / "cache",
    )
    s3.objects.clear()
    stage = tmp_path / "stage"
    args = cli.build_parser().parse_args(
        ["build", "coralscapes_v2", "--stage-dir", str(stage), *flags]
    )

    with pytest.raises(PublishRefused, match="is not published"):
        args.run(args, s3)

    assert not stage.exists() or not [f for f in stage.rglob("*") if f.is_file()]


def test_curated_name_disagreeing_with_the_vocabulary_fails_the_build(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="alpha"):
        build(monkeypatch, tmp_path, csv="label_id,name,mermaid_benthic_attribute\n1,wrong,x\n")

    assert not (tmp_path / "stage" / DATASET_BUCKET / "datasets").exists()


def test_label_counts_are_mask_pixel_counts_without_label_zero(monkeypatch, tmp_path):
    version = build(monkeypatch, tmp_path)

    counts = sorted(
        (c["image_id"], c["label_id"], c["n"]) for c in table(version, "stats/label_counts.parquet")
    )
    assert counts == [("a1", 2, 4), ("a1", 7, 3), ("b1", 1, 6)]


def test_gif_image_is_dropped_with_its_mask_and_its_id_logged(monkeypatch, tmp_path, caplog):
    shards = default_shards()
    shards["instances/train-00000-of-00001.parquet"] = shard(
        ["a1", "gifimg"], [IMG_A, b"GIF89a-not-supported"], [MASK, MASK]
    )

    with caplog.at_level("WARNING"):
        version = build(monkeypatch, tmp_path, shards=shards)

    assert {r["image_id"] for r in table(version, "images.parquet")} == {"a1", "b1"}
    assert not (images_root(version) / "train" / "gifimg_label.png").exists()
    dropped = json.loads((version / "manifest.json").read_bytes())["stats"]["dropped"]
    assert dropped["image_unreadable_header"] == 1
    assert "gifimg" in caplog.text


def test_mask_that_is_not_png_drops_the_image(monkeypatch, tmp_path):
    shards = default_shards()
    shards["instances/train-00000-of-00001.parquet"] = shard(
        ["a1", "badmask"], [IMG_A, IMG_A], [MASK, jpeg_bytes(4, 3)]
    )

    version = build(monkeypatch, tmp_path, shards=shards)

    assert {r["image_id"] for r in table(version, "images.parquet")} == {"a1", "b1"}
    assert not (images_root(version) / "train" / "badmask.jpg").exists()
    dropped = json.loads((version / "manifest.json").read_bytes())["stats"]["dropped"]
    assert dropped["image_unreadable_header"] == 1


def stage_with_bad_mask(monkeypatch, tmp_path, caplog, image: bytes, mask: bytes):
    """Build with a train row ``bad`` between the good row ``a1`` and the validation row ``b1``."""
    shards = default_shards()
    shards["instances/train-00000-of-00001.parquet"] = shard(
        ["a1", "bad"], [IMG_A, image], [MASK, mask]
    )
    with caplog.at_level("WARNING"):
        version = build(monkeypatch, tmp_path, shards=shards)
    return version, json.loads((version / "manifest.json").read_bytes())["stats"]["dropped"]


def assert_bad_row_dropped(version: Path, dropped: dict[str, int], caplog) -> None:
    assert {r["image_id"] for r in table(version, "images.parquet")} == {"a1", "b1"}
    assert not list(images_root(version).rglob("bad*"))
    assert "bad" not in version.joinpath("uploads.jsonl").read_text()
    assert {c["image_id"] for c in table(version, "stats/label_counts.parquet")} == {"a1", "b1"}
    assert dropped["mask_invalid"] == 1
    assert dropped["image_unreadable_header"] == 0
    assert "bad" in caplog.text


def test_mask_size_differing_from_the_image_drops_the_row(monkeypatch, tmp_path, caplog):
    # Image 5x3, mask 4x3.
    version, dropped = stage_with_bad_mask(
        monkeypatch, tmp_path, caplog, jpeg_bytes(5, 3), mask_png(PIXELS, 4, 3)
    )

    assert_bad_row_dropped(version, dropped, caplog)


def test_rgb_mask_drops_the_row(monkeypatch, tmp_path, caplog):
    version, dropped = stage_with_bad_mask(monkeypatch, tmp_path, caplog, IMG_A, png_bytes(4, 3))

    assert_bad_row_dropped(version, dropped, caplog)


def test_mask_value_outside_the_vocabulary_drops_the_row(monkeypatch, tmp_path, caplog):
    # The vocabulary ids are 1, 2, 7 and 9, so 8 is outside it.
    version, dropped = stage_with_bad_mask(
        monkeypatch, tmp_path, caplog, IMG_A, mask_png([0, 8] * 6, 4, 3)
    )

    assert_bad_row_dropped(version, dropped, caplog)


def test_mask_value_at_the_vocabulary_maximum_is_kept(monkeypatch, tmp_path):
    shards = default_shards()
    shards["instances/train-00000-of-00001.parquet"] = shard(
        ["edge"], [IMG_A], [mask_png([0, 7] * 6, 4, 3)]
    )

    version = build(monkeypatch, tmp_path, shards=shards)

    assert {r["image_id"] for r in table(version, "images.parquet")} == {"edge", "b1"}
    dropped = json.loads((version / "manifest.json").read_bytes())["stats"]["dropped"]
    assert dropped["mask_invalid"] == 0


def test_sixteen_bit_mask_with_vocabulary_ids_is_kept(monkeypatch, tmp_path):
    buf = io.BytesIO()
    Image.fromarray(np.array([[0, 2, 7, 7]] * 3, dtype=np.uint16)).save(buf, format="PNG")
    shards = default_shards()
    shards["instances/train-00000-of-00001.parquet"] = shard(["deep"], [IMG_A], [buf.getvalue()])

    version = build(monkeypatch, tmp_path, shards=shards)

    assert {r["image_id"] for r in table(version, "images.parquet")} == {"deep", "b1"}


def test_duplicate_stems_fail_the_build(monkeypatch, tmp_path):
    shards = default_shards()
    shards["instances/validation-00000-of-00001.parquet"] = shard(["a1"], [IMG_B], [MASK_B])

    with pytest.raises(ValueError, match="a1"):
        build(monkeypatch, tmp_path, shards=shards)


def test_listing_without_a_matching_shard_fails_the_build(monkeypatch, tmp_path):
    shards = {
        "data/train-00000-of-00001.parquet": default_shards()["data/train-00000-of-00001.parquet"]
    }

    with pytest.raises(ValueError, match="no shard"):
        build(monkeypatch, tmp_path, shards=shards)


def test_parquet_in_the_shard_directory_that_misses_the_pattern_fails_the_build(
    monkeypatch, tmp_path
):
    shards = default_shards()
    shards["instances/val-00000-of-00001.parquet"] = shard(["c1"], [IMG_B], [MASK_B])

    with pytest.raises(ValueError, match="instances/val-00000-of-00001.parquet"):
        build(monkeypatch, tmp_path, shards=shards)


def test_uploads_jsonl_lists_each_staged_file_with_its_destination(monkeypatch, tmp_path):
    version = build(monkeypatch, tmp_path)

    lines = (version / "uploads.jsonl").read_text().splitlines()
    uploads = {u["dst_key"]: u for u in map(json.loads, lines)}
    assert sorted(uploads) == [
        "images/coralscapes_v2/train/a1.jpg",
        "images/coralscapes_v2/train/a1_label.png",
        "images/coralscapes_v2/validation/b1.png",
        "images/coralscapes_v2/validation/b1_label.png",
    ]
    assert uploads["images/coralscapes_v2/train/a1.jpg"] == {
        "local_path": f"{DATASET_BUCKET}/images/coralscapes_v2/train/a1.jpg",
        "dst_bucket": DATASET_BUCKET,
        "dst_key": "images/coralscapes_v2/train/a1.jpg",
        "size": len(IMG_A),
        "crc64nvme": crc64nvme(IMG_A),
        "content_type": "image/jpeg",
    }
    assert uploads["images/coralscapes_v2/train/a1_label.png"]["content_type"] == "image/png"
