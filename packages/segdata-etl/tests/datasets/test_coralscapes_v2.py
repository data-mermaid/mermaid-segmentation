"""Tests for ``segdata pool ingest coralscapes_v2``: one dense part per Hugging Face split."""

from __future__ import annotations

import hashlib
import io
import json
import shlex
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from PIL import Image
from pool.test_seed import publish_pool
from s3_fake import FakeS3, crc64nvme

from segdata_etl import cli
from segdata_etl.common.labels import load_taxonomy
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.taxonomy import taxonomy_pin

from .conftest import (
    TAXONOMY_VERSION,
    Part,
    Staged,
    crc8,
    ingest_args,
    jpeg,
    make_repo,
    open_staged,
    png,
    publish_fixture_taxonomy,
)
from .hf_helpers import image_col, install_hub, mask_png

DATASET = "coralscapes_v2"
SHA = "8a4567b2fbec14882e09aebff63a7a1ca5e24dca"
# Label 1 resolves in the fixture taxonomy, 2 and 9 have no target and 7 targets a name the taxonomy
# lacks.
CSV = "label_id,name,mermaid_benthic_attribute\n1,alpha,hard coral\n2,beta,\n7,gamma,unobtainium\n9,delta,\n"
ID2LABEL = {"1": "alpha", "2": "beta", "7": "gamma", "9": "delta"}
# 4x3 mask: label 0 x5, label 2 x4, label 7 x3.
PIXELS = [0, 0, 0, 0, 0, 2, 2, 2, 2, 7, 7, 7]

IMG_A = jpeg(4, 3)
IMG_B = png(3, 2)
MASK = mask_png(PIXELS, 4, 3)
MASK_B = mask_png([1] * 6, 3, 2)
GIF = b"GIF89a-not-supported"
TRAIN_SHARD = "instances/train-00000-of-00001.parquet"
NO_DROPS = {"image_unreadable_header": 0, "mask_invalid": 0}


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
        TRAIN_SHARD: shard(["a1"], [IMG_A], [MASK]),
        "instances/test-00000-of-00001.parquet": shard(["b1"], [IMG_B], [MASK_B], "s2"),
        "data/train-00000-of-00001.parquet": shard(["ignored"], [IMG_A], [MASK]),
    }


def with_train(stems: list[str], images: list[bytes], masks: list[bytes]) -> dict[str, Any]:
    """The default shards with the train shard replaced by these rows."""
    return {**default_shards(), TRAIN_SHARD: shard(stems, images, masks)}


def install(monkeypatch, tmp_path, *, shards=None, csv=CSV):
    """Install the fixture hub and a clean repo; return the hub."""
    make_repo(tmp_path, monkeypatch)
    return install_hub(
        monkeypatch,
        tmp_path,
        vocabulary=("id2label.json", ID2LABEL),
        curated_csv=(DATASET, csv),
        shards=default_shards() if shards is None else shards,
    )


def ingest(
    monkeypatch, tmp_path, *, shards=None, csv=CSV, s3=None, stage_name="stage", status=0
) -> Staged:
    """Run ``pool ingest coralscapes_v2`` expecting ``status``; return what it staged.

    The fixture taxonomy is published into ``s3``, a fresh fake when not given.
    """
    hub = install(monkeypatch, tmp_path, shards=shards, csv=csv)
    s3 = s3 if s3 is not None else FakeS3()
    sha = publish_fixture_taxonomy(s3, tmp_path / "repo")
    stage = tmp_path / stage_name
    args = ingest_args(DATASET, stage, sha)
    assert args.run(args, s3) == status
    assert {r for _, _, r in hub.downloaded} == {SHA}
    return open_staged(stage, DATASET, sha)


def rows(part: Part) -> dict[str, dict[str, Any]]:
    return {r["image_id"]: r for r in part.images.to_pylist()}


def counts(part: Part) -> list[tuple[str, int, int]]:
    assert part.label_counts is not None
    return sorted((c["image_id"], c["label_id"], c["n"]) for c in part.label_counts.to_pylist())


def images_root(staged: Staged) -> Path:
    return staged.stage / DATASET_BUCKET / "images" / DATASET


def test_each_split_becomes_a_dense_part_of_its_rows_with_fields_from_the_bytes(
    monkeypatch, tmp_path
):
    staged = ingest(monkeypatch, tmp_path)

    assert list(staged.parts) == ["test", "train"]
    assert {p.ingest.kind for p in staged.parts.values()} == {"dense"}
    a = rows(staged.parts["train"])["a1"]
    assert set(rows(staged.parts["train"])) == {"a1"}
    assert (images_root(staged) / "train" / "a1.jpg").read_bytes() == IMG_A
    assert (images_root(staged) / "train" / "a1_label.png").read_bytes() == MASK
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
    b = rows(staged.parts["test"])["b1"]
    assert set(rows(staged.parts["test"])) == {"b1"}
    assert (b["group"], b["media_type"]) == ("test", "image/png")


def test_label_counts_are_each_parts_mask_pixel_counts_without_label_zero(monkeypatch, tmp_path):
    staged = ingest(monkeypatch, tmp_path)

    assert counts(staged.parts["train"]) == [("a1", 2, 4), ("a1", 7, 3)]
    assert counts(staged.parts["test"]) == [("b1", 1, 6)]


def test_each_parts_uploads_list_only_its_image_and_mask(monkeypatch, tmp_path):
    staged = ingest(monkeypatch, tmp_path)

    train = {u["dst_key"]: u for u in staged.parts["train"].uploads}
    test = [u["dst_key"] for u in staged.parts["test"].uploads]
    assert sorted(train) == [
        "images/coralscapes_v2/train/a1.jpg",
        "images/coralscapes_v2/train/a1_label.png",
    ]
    assert test == ["images/coralscapes_v2/test/b1.png", "images/coralscapes_v2/test/b1_label.png"]
    assert train["images/coralscapes_v2/train/a1.jpg"] == {
        "local_path": f"{DATASET_BUCKET}/images/coralscapes_v2/train/a1.jpg",
        "dst_bucket": DATASET_BUCKET,
        "dst_key": "images/coralscapes_v2/train/a1.jpg",
        "size": len(IMG_A),
        "crc64nvme": crc64nvme(IMG_A),
        "content_type": "image/jpeg",
    }
    assert train["images/coralscapes_v2/train/a1_label.png"]["content_type"] == "image/png"
    assert staged.parts["train"].copies == []


def test_part_records_the_hf_source_the_image_store_and_the_pool_ingest_command(
    monkeypatch, tmp_path
):
    staged = ingest(monkeypatch, tmp_path)

    part = staged.parts["train"].ingest
    assert part.source.uri == "hf://datasets/josauder/coralscapesV2"
    assert part.source.revision == SHA
    assert part.source.license == "apache-2.0"
    assert part.image_store.prefix == "images/coralscapes_v2/"
    assert part.etl.command == shlex.join(
        [
            "segdata",
            "pool",
            "ingest",
            "coralscapes_v2",
            "--stage-dir",
            str(staged.stage),
            "--revision",
            SHA,
            "--taxonomy-version",
            TAXONOMY_VERSION,
            "--taxonomy-manifest-sha256",
            staged.taxonomy_sha,
        ]
    )


def test_recorded_command_with_a_spaced_stage_dir_parses_back_to_it(monkeypatch, tmp_path):
    staged = ingest(monkeypatch, tmp_path, stage_name="my stage")

    command = staged.parts["train"].ingest.etl.command

    args = cli.build_parser().parse_args(shlex.split(command)[1:])
    assert args.stage_dir == tmp_path / "my stage"


def test_instance_ids_are_not_staged(monkeypatch, tmp_path):
    staged = ingest(monkeypatch, tmp_path)

    files = sorted(p.name for p in images_root(staged).rglob("*") if p.is_file())
    assert files == ["a1.jpg", "a1_label.png", "b1.png", "b1_label.png"]


def test_registry_labels_join_the_curated_map_and_resolve_targets_in_the_taxonomy(
    monkeypatch, tmp_path
):
    staged = ingest(monkeypatch, tmp_path)

    labels = {r["label_id"]: r for r in staged.registry.labels.to_pylist()}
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
    staged = ingest(monkeypatch, tmp_path)

    labels = {r["label_id"]: r for r in staged.registry.labels.to_pylist()}
    assert labels[7]["mermaid_benthic_attribute"] == "unobtainium"
    assert labels[7]["mermaid_benthic_attribute_id"] is None


def test_registry_pins_the_taxonomy_and_records_the_curated_label_mapping(monkeypatch, tmp_path):
    staged = ingest(monkeypatch, tmp_path)

    registry = staged.registry.ingest
    assert registry.taxonomy is not None
    assert registry.taxonomy.model_dump() == {
        "name": "mermaid-benthic",
        "version": TAXONOMY_VERSION,
        "manifest_sha256": staged.taxonomy_sha,
    }
    mapping = registry.label_mapping
    assert mapping is not None
    assert (mapping.source, mapping.n_labels, mapping.n_mapped, mapping.n_unresolved) == (
        "curated",
        4,
        2,
        1,
    )
    assert mapping.sha256 == hashlib.sha256(CSV.encode()).hexdigest()
    assert mapping.path is not None
    assert mapping.path.endswith("curated/coralscapes_v2.csv")
    assert mapping.git_ref == "abcdef1234567"


def test_reingesting_the_published_revision_stages_no_part_and_no_registry(monkeypatch, tmp_path):
    s3 = FakeS3()
    first = ingest(monkeypatch, tmp_path, s3=s3)
    publish_pool(s3, first.stage)
    again = tmp_path / "again"
    args = ingest_args(DATASET, again, first.taxonomy_sha)

    assert args.run(args, s3) == 0

    assert not (again / DATASET_BUCKET / "pool").exists()


def test_reingesting_changed_mask_bytes_stages_them_at_a_crc_suffixed_mask_key_only(
    monkeypatch, tmp_path
):
    s3 = FakeS3()
    first = ingest(monkeypatch, tmp_path, s3=s3)
    publish_pool(s3, first.stage)
    changed = mask_png([2] * 12, 4, 3)
    install_hub(
        monkeypatch,
        tmp_path / "second",
        vocabulary=("id2label.json", ID2LABEL),
        curated_csv=(DATASET, CSV),
        shards=with_train(["a1"], [IMG_A], [changed]),
    )
    again = tmp_path / "again"
    args = ingest_args(DATASET, again, first.taxonomy_sha)

    assert args.run(args, s3) == 0

    (part,) = open_staged(again, DATASET, first.taxonomy_sha).parts.values()
    suffixed = f"train/a1~{crc8(changed)}_label.png"
    assert (rows(part)["a1"]["key"], rows(part)["a1"]["mask_key"]) == ("train/a1.jpg", suffixed)
    assert [u["dst_key"] for u in part.uploads] == [f"images/{DATASET}/{suffixed}"]
    staged_images = again / DATASET_BUCKET / "images" / DATASET
    assert [p for p in staged_images.rglob("*") if p.is_file()] == [staged_images / suffixed]
    assert (staged_images / suffixed).read_bytes() == changed


def test_a_taxonomy_pin_cached_but_not_published_refuses_the_ingest(monkeypatch, tmp_path):
    install(monkeypatch, tmp_path)
    s3 = FakeS3()
    sha = publish_fixture_taxonomy(s3, tmp_path / "repo")
    stage = tmp_path / "stage"
    args = ingest_args(DATASET, stage, sha)
    load_taxonomy(s3, DATASET_BUCKET, taxonomy_pin(TAXONOMY_VERSION, sha), cache_dir=args.cache_dir)
    s3.objects.clear()

    with pytest.raises(PublishRefused, match="is not published"):
        args.run(args, s3)

    assert not stage.exists() or not [f for f in stage.rglob("*") if f.is_file()]


def test_curated_name_disagreeing_with_the_vocabulary_fails_the_ingest(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="alpha"):
        ingest(monkeypatch, tmp_path, csv="label_id,name,mermaid_benthic_attribute\n1,wrong,x\n")

    assert not (tmp_path / "stage" / DATASET_BUCKET / "pool").exists()


def test_vocabulary_id_missing_from_the_curated_map_fails_the_ingest(monkeypatch, tmp_path):
    csv = "label_id,name,mermaid_benthic_attribute\n1,alpha,hard coral\n2,beta,\n7,gamma,x\n"

    with pytest.raises(ValueError, match=r"no row for vocabulary label ids \[9\]"):
        ingest(monkeypatch, tmp_path, csv=csv)


def test_gif_image_is_dropped_with_its_mask_counted_in_its_own_part(monkeypatch, tmp_path, caplog):
    shards = with_train(["a1", "gifimg"], [IMG_A, GIF], [MASK, MASK])

    with caplog.at_level("WARNING"):
        staged = ingest(monkeypatch, tmp_path, shards=shards)

    assert set(rows(staged.parts["train"])) == {"a1"}
    assert not (images_root(staged) / "train" / "gifimg_label.png").exists()
    assert staged.parts["train"].ingest.stats.dropped == {
        "image_unreadable_header": 1,
        "mask_invalid": 0,
    }
    assert staged.parts["test"].ingest.stats.dropped == NO_DROPS
    assert "gifimg" in caplog.text


def test_mask_that_is_not_png_drops_the_image(monkeypatch, tmp_path):
    shards = with_train(["a1", "badmask"], [IMG_A, IMG_A], [MASK, jpeg(4, 3)])

    staged = ingest(monkeypatch, tmp_path, shards=shards)

    assert set(rows(staged.parts["train"])) == {"a1"}
    assert not (images_root(staged) / "train" / "badmask.jpg").exists()
    assert staged.parts["train"].ingest.stats.dropped["image_unreadable_header"] == 1


def stage_with_bad_mask(monkeypatch, tmp_path, caplog, image: bytes, mask: bytes) -> Staged:
    """Ingest with a train row ``bad`` after the good row ``a1``; the test split holds ``b1``."""
    with caplog.at_level("WARNING"):
        return ingest(
            monkeypatch, tmp_path, shards=with_train(["a1", "bad"], [IMG_A, image], [MASK, mask])
        )


def assert_bad_row_dropped(staged: Staged, caplog) -> None:
    train = staged.parts["train"]
    assert set(rows(train)) == {"a1"}
    assert not list(images_root(staged).rglob("bad*"))
    assert not [u for u in train.uploads if "bad" in u["dst_key"]]
    assert {c[0] for c in counts(train)} == {"a1"}
    assert train.ingest.stats.dropped == {"image_unreadable_header": 0, "mask_invalid": 1}
    assert staged.parts["test"].ingest.stats.dropped == NO_DROPS
    assert "bad" in caplog.text


def test_mask_size_differing_from_the_image_drops_the_row(monkeypatch, tmp_path, caplog):
    # Image 5x3, mask 4x3.
    staged = stage_with_bad_mask(monkeypatch, tmp_path, caplog, jpeg(5, 3), mask_png(PIXELS, 4, 3))

    assert_bad_row_dropped(staged, caplog)


def test_rgb_mask_drops_the_row(monkeypatch, tmp_path, caplog):
    staged = stage_with_bad_mask(monkeypatch, tmp_path, caplog, IMG_A, png(4, 3))

    assert_bad_row_dropped(staged, caplog)


def test_mask_value_outside_the_vocabulary_drops_the_row(monkeypatch, tmp_path, caplog):
    # The vocabulary ids are 1, 2, 7 and 9, so 8 is outside it.
    staged = stage_with_bad_mask(monkeypatch, tmp_path, caplog, IMG_A, mask_png([0, 8] * 6, 4, 3))

    assert_bad_row_dropped(staged, caplog)


def test_a_split_whose_rows_are_all_dropped_stages_no_part_and_exits_1(
    monkeypatch, tmp_path, caplog
):
    with caplog.at_level("ERROR"):
        staged = ingest(monkeypatch, tmp_path, shards=with_train(["g1"], [GIF], [MASK]), status=1)

    assert list(staged.parts) == ["test"]
    assert set(rows(staged.parts["test"])) == {"b1"}
    assert "train" in caplog.text
    assert "'image_unreadable_header': 1" in caplog.text


def test_mask_value_at_the_vocabulary_maximum_is_kept(monkeypatch, tmp_path):
    shards = with_train(["edge"], [IMG_A], [mask_png([0, 7] * 6, 4, 3)])

    staged = ingest(monkeypatch, tmp_path, shards=shards)

    assert set(rows(staged.parts["train"])) == {"edge"}
    assert staged.parts["train"].ingest.stats.dropped["mask_invalid"] == 0


def test_sixteen_bit_mask_with_vocabulary_ids_is_kept(monkeypatch, tmp_path):
    buf = io.BytesIO()
    Image.fromarray(np.array([[0, 2, 7, 7]] * 3, dtype=np.uint16)).save(buf, format="PNG")

    staged = ingest(monkeypatch, tmp_path, shards=with_train(["deep"], [IMG_A], [buf.getvalue()]))

    assert set(rows(staged.parts["train"])) == {"deep"}


def test_duplicate_stems_fail_the_ingest(monkeypatch, tmp_path):
    shards = default_shards()
    shards["instances/test-00000-of-00001.parquet"] = shard(["a1"], [IMG_B], [MASK_B])

    with pytest.raises(ValueError, match="a1"):
        ingest(monkeypatch, tmp_path, shards=shards)


def test_listing_without_a_matching_shard_fails_the_ingest(monkeypatch, tmp_path):
    shards = {
        "data/train-00000-of-00001.parquet": default_shards()["data/train-00000-of-00001.parquet"]
    }

    with pytest.raises(ValueError, match="no shard"):
        ingest(monkeypatch, tmp_path, shards=shards)


def test_parquet_in_the_shard_directory_that_misses_the_pattern_fails_the_ingest(
    monkeypatch, tmp_path
):
    shards = default_shards()
    shards["instances/val-00000-of-00001.parquet"] = shard(["c1"], [IMG_B], [MASK_B])

    with pytest.raises(ValueError, match="instances/val-00000-of-00001.parquet"):
        ingest(monkeypatch, tmp_path, shards=shards)
