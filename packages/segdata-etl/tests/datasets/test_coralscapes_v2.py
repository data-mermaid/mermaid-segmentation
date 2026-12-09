"""``segdata build coralscapes_v2`` from a faked Hugging Face revision into a local stage."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
from s3_fake import FakeS3, crc64nvme
from taxonomy_fixtures import publish_fixture_taxonomy

from segdata_etl.datasets import coralscapes_v2, mermaid
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused

from .conftest import Version, build_args, crc8, ingested_etag, jpeg, open_version, png
from .hf_helpers import image_col, install_hub, mask_png
from .test_mermaid import IMAGES as MERMAID_IMAGES
from .test_mermaid import ROWS as MERMAID_ROWS
from .test_mermaid import _args as mermaid_args
from .test_mermaid import _seed as seed_mermaid

DATASET = "coralscapes_v2"
PREFIX = f"images/{DATASET}/"
# Label 1 resolves in the fixture taxonomy; 2 has no target and 7 targets a name it lacks.
CSV = "label_id,name,mermaid_benthic_attribute\n1,alpha,hard coral\n2,beta,\n7,gamma,unobtainium\n"
ID2LABEL = {"1": "alpha", "2": "beta", "7": "gamma"}

A1 = jpeg(4, 3)
A1_MASK = mask_png([0] * 5 + [2] * 4 + [7] * 3, 4, 3)
B1 = png(3, 2)
B1_MASK = mask_png([1] * 6, 3, 2)
B2 = jpeg(5, 3)
B2_MASK = mask_png([0] * 5 + [1] * 5 + [2] * 5, 5, 3)


def _shard(stems: list[str], images: list[bytes], masks: list[bytes], site: str) -> dict[str, Any]:
    return {
        "image": image_col(images),
        "label": image_col(masks),
        "stem": pa.array(stems),
        "site": pa.array([site] * len(stems)),
    }


def _install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, a1: tuple[bytes, bytes] = (A1, A1_MASK)
) -> Any:
    """Install the fixture hub; ``a1`` is the ``(image, mask)`` bytes of the train row."""
    shards = {
        "instances/train-00000-of-00001.parquet": _shard(["a1"], [a1[0]], [a1[1]], "s1"),
        "instances/validation-00000-of-00001.parquet": _shard(
            ["b1", "b2"], [B1, B2], [B1_MASK, B2_MASK], "s2"
        ),
    }
    return install_hub(
        monkeypatch,
        tmp_path,
        dataset=DATASET,
        vocabulary=("id2label.json", ID2LABEL),
        curated_csv=CSV,
        shards=shards,
    )


def _build(s3: FakeS3, repo: Path, tmp_path: Path) -> Version:
    stage = tmp_path / "stage"
    args = build_args(DATASET, stage, publish_fixture_taxonomy(s3, repo))
    assert coralscapes_v2.build(args, s3) == 0
    return open_version(stage, DATASET)


@pytest.fixture
def staged(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Version:
    hub = _install(monkeypatch, tmp_path)
    version = _build(FakeS3(), repo, tmp_path)
    assert hub.revisions == {coralscapes_v2.SOURCE.revision}
    return version


def _keys(version: Version) -> dict[str, tuple[str, str]]:
    return {r["image_id"]: (r["key"], r["mask_key"]) for r in version.images.to_pylist()}


def test_build_stages_a_v1_dense_version_keyed_by_group_and_stem(staged: Version) -> None:
    assert (staged.manifest.schema_version, staged.manifest.kind) == (1, "dense")
    assert staged.points is None
    assert _keys(staged) == {
        "a1": ("train/a1.jpg", "train/a1_label.png"),
        "b1": ("validation/b1.png", "validation/b1_label.png"),
        "b2": ("validation/b2.jpg", "validation/b2_label.png"),
    }
    row = next(r for r in staged.images.to_pylist() if r["image_id"] == "a1")
    assert (row["group"], row["media_type"], row["width"], row["height"]) == (
        "train",
        "image/jpeg",
        4,
        3,
    )
    assert (row["etag"], row["mask_etag"]) == (ingested_etag(A1), ingested_etag(A1_MASK))
    assert (row["size"], row["crc64nvme"]) == (len(A1), crc64nvme(A1))
    assert (row["mask_size"], row["mask_crc64nvme"]) == (len(A1_MASK), crc64nvme(A1_MASK))


def test_build_uploads_every_image_and_mask_and_stages_their_bytes(
    staged: Version, tmp_path: Path
) -> None:
    expected = {
        "train/a1.jpg": A1,
        "train/a1_label.png": A1_MASK,
        "validation/b1.png": B1,
        "validation/b1_label.png": B1_MASK,
        "validation/b2.jpg": B2,
        "validation/b2_label.png": B2_MASK,
    }
    assert {u["dst_key"]: u["crc64nvme"] for u in staged.uploads} == {
        PREFIX + key: crc64nvme(data) for key, data in expected.items()
    }
    root = tmp_path / "stage" / DATASET_BUCKET / PREFIX
    assert {key: (root / key).read_bytes() for key in expected} == expected
    assert staged.copies == []


def test_build_counts_mask_pixels_per_label_without_label_zero(staged: Version) -> None:
    assert sorted(
        (c["image_id"], c["label_id"], c["n"]) for c in staged.label_counts.to_pylist()
    ) == [("a1", 2, 4), ("a1", 7, 3), ("b1", 1, 6), ("b2", 1, 5), ("b2", 2, 5)]


def test_build_maps_the_vocabulary_through_the_curated_csv_into_the_taxonomy(
    staged: Version,
) -> None:
    assert [
        (
            r["label_id"],
            r["name"],
            r["mermaid_benthic_attribute_id"],
            r["mermaid_benthic_attribute"],
        )
        for r in staged.labels.to_pylist()
    ] == [
        (1, "alpha", "ba-hc", "Hard coral"),
        (2, "beta", None, None),
        (7, "gamma", None, "unobtainium"),
    ]


def test_build_records_the_pinned_revision_citation_and_license(staged: Version) -> None:
    source = staged.manifest.source
    assert source.type == "huggingface"
    assert source.uri == "hf://datasets/josauder/coralscapesV2"
    assert source.revision == "8a4567b2fbec14882e09aebff63a7a1ca5e24dca"
    assert source.license == "apache-2.0"
    assert source.citation is not None and source.citation.startswith("Sauder et al.")
    assert staged.manifest.stats.dropped == {"image_unreadable_header": 0, "mask_invalid": 0}


def test_build_keeps_the_key_of_stored_identical_bytes_and_does_not_upload_them(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, tmp_path)
    s3 = FakeS3()
    s3.put(DATASET_BUCKET, PREFIX + "train/a1.jpg", A1)
    s3.put(DATASET_BUCKET, PREFIX + "validation/b2_label.png", B2_MASK)

    staged = _build(s3, repo, tmp_path)

    assert _keys(staged)["a1"] == ("train/a1.jpg", "train/a1_label.png")
    uploaded = {u["dst_key"] for u in staged.uploads}
    assert PREFIX + "train/a1.jpg" not in uploaded
    assert PREFIX + "validation/b2_label.png" not in uploaded
    assert len(uploaded) == 4
    staged_files = {
        p.relative_to(tmp_path / "stage" / DATASET_BUCKET).as_posix()
        for p in (tmp_path / "stage" / DATASET_BUCKET / "images").rglob("*")
        if p.is_file()
    }
    assert staged_files == uploaded


def test_build_suffixes_the_key_of_stored_other_bytes_and_uploads_the_new_ones(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, tmp_path)
    s3 = FakeS3()
    s3.put(DATASET_BUCKET, PREFIX + "validation/b1.png", png(9, 9))
    s3.put(DATASET_BUCKET, PREFIX + "validation/b1_label.png", mask_png([1] * 4, 2, 2))

    staged = _build(s3, repo, tmp_path)

    assert _keys(staged)["b1"] == (
        f"validation/b1~{crc8(B1)}.png",
        f"validation/b1~{crc8(B1_MASK)}_label.png",
    )
    uploaded = {u["dst_key"] for u in staged.uploads}
    assert PREFIX + f"validation/b1~{crc8(B1)}.png" in uploaded
    assert PREFIX + f"validation/b1~{crc8(B1_MASK)}_label.png" in uploaded
    assert PREFIX + "validation/b1.png" not in uploaded


def test_build_drops_an_image_with_an_unreadable_header_and_counts_it(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, tmp_path, a1=(b"not an image", A1_MASK))

    staged = _build(FakeS3(), repo, tmp_path)

    assert sorted(_keys(staged)) == ["b1", "b2"]
    assert staged.manifest.stats.dropped == {"image_unreadable_header": 1, "mask_invalid": 0}


def test_build_drops_an_image_whose_mask_holds_an_id_outside_the_vocabulary_and_counts_it(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install(monkeypatch, tmp_path, a1=(A1, mask_png([0] * 5 + [9] * 7, 4, 3)))

    staged = _build(FakeS3(), repo, tmp_path)

    assert sorted(_keys(staged)) == ["b1", "b2"]
    assert staged.manifest.stats.dropped == {"image_unreadable_header": 0, "mask_invalid": 1}


@pytest.mark.parametrize("kind", ["mermaid", "dense"])
def test_build_refuses_an_unpublished_taxonomy_pin_before_staging(
    kind: str, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s3 = FakeS3()
    stage = tmp_path / "stage"
    if kind == "mermaid":
        seed_mermaid(s3, MERMAID_ROWS, MERMAID_IMAGES)
        args = mermaid_args(stage, "0" * 64)
        build = mermaid.build
    else:
        _install(monkeypatch, tmp_path)
        args = build_args(DATASET, stage, "0" * 64)
        build = coralscapes_v2.build

    with pytest.raises(PublishRefused, match="is not published"):
        build(args, s3)

    assert not stage.exists()
