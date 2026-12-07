"""``segdata pool ingest moorea_labeled_corals`` from a fake ingest prefix into a local stage.

The staging every external ingest shares (per-group parts, the registry, drops by group, the
recorded command, re-ingesting a published prefix) is tested here, once for all four ingests.
"""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml
from pool.test_build import run_build
from pool.test_seed import publish_pool
from s3_fake import FakeS3

from segdata_etl.datasets import moorea_labeled_corals
from segdata_spec import DATASET_BUCKET
from segdata_spec.manifest import Pin

from .conftest import (
    INGEST_BUCKET,
    TAXONOMY_VERSION,
    Staged,
    assert_copies_match_sources,
    assert_curated_label_mapping,
    crc8,
    ingest_args,
    ingest_manifest_bytes,
    ingested_etag,
    jpeg,
    make_repo,
    no_mask,
    png,
    probed_columns,
    stage_pool,
)

DATASET = moorea_labeled_corals.DATASET
PREFIX = "external_validation_datasets/moorea_labeled_corals/"
CLASSES = {"unlabeled": 0, "Acrop": 3, "Sand": 8, "Porit": 11}
# (year, image_id, ext) -> bytes
IMAGES = {
    ("2008", "mcr_a", ".jpg"): jpeg(7, 5),
    ("2008", "mcr_b", ".png"): png(6, 4),
    ("2009", "mcr_c", ".jpg"): jpeg(5, 3),
}
Annotation = tuple[str, str, str, int, int, str, str]
ANNOTATIONS: list[Annotation] = [
    ("2008", "mcr_a", ".jpg", 1, 2, "Acrop", "ACROP"),
    ("2008", "mcr_b", ".png", 3, 5, "Sand", "sand"),
    ("2009", "mcr_c", ".jpg", 2, 4, "Porit", "Porit"),
    ("2009", "mcr_c", ".jpg", 0, 0, "Acrop", "acrop"),
]
UNREADABLE = b"not an image"


def _parquet(rows: list[Annotation]) -> bytes:
    columns = ["year", "image_id", "image_ext", "row", "col"]
    buf = io.BytesIO()
    frame = pd.DataFrame(rows, columns=[*columns, "source_label_name", "raw_label_name"])
    frame.to_parquet(buf, index=False)
    return buf.getvalue()


def _ingested(
    s3: FakeS3,
    annotations: list[Annotation] = ANNOTATIONS,
    images: dict[tuple[str, str, str], bytes] = IMAGES,
) -> None:
    dropped = {"damaged_images": 2, "off_annotations": 13}
    files = {
        "manifest.json": ingest_manifest_bytes("moorea_labeled_corals", dropped),
        "classes.json": json.dumps(CLASSES).encode(),
        "moorea_labeled_corals_annotations.parquet": _parquet(annotations),
    }
    for (year, image_id, ext), data in images.items():
        files[f"images/{year}/{image_id}{ext}"] = data
    for name, data in files.items():
        s3.put(INGEST_BUCKET, PREFIX + name, data)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


@pytest.fixture
def s3() -> FakeS3:
    fake = FakeS3()
    _ingested(fake)
    return fake


@pytest.fixture
def staged(s3: FakeS3, repo: Path, tmp_path: Path) -> Staged:
    return stage_pool(DATASET, s3, repo, tmp_path)


def test_ingest_groups_images_by_year_and_keeps_the_png_extension(staged: Staged) -> None:
    def row(year: str, image_id: str, ext: str, media: str, w: int, h: int) -> dict[str, object]:
        data = IMAGES[(year, image_id, f".{ext}")]
        return {
            "image_id": image_id,
            "key": f"{year}/{image_id}.{ext}",
            **probed_columns(data),
            "media_type": media,
            "width": w,
            "height": h,
            "group": year,
            **no_mask(),
            "source_fingerprint": ingested_etag(data),
            "source_name": f"{image_id}.{ext}",
            "attrs": None,
        }

    assert sorted(staged.rows("images"), key=lambda r: r["image_id"]) == [
        row("2008", "mcr_a", "jpg", "image/jpeg", 7, 5),
        row("2008", "mcr_b", "png", "image/png", 6, 4),
        row("2009", "mcr_c", "jpg", "image/jpeg", 5, 3),
    ]


def test_ingest_takes_point_labels_from_the_case_merged_source_label_name(staged: Staged) -> None:
    assert staged.rows("points") == [
        {"image_id": "mcr_a", "row": 1, "col": 2, "label_id": 3, "annotator": "default"},
        {"image_id": "mcr_b", "row": 3, "col": 5, "label_id": 8, "annotator": "default"},
        {"image_id": "mcr_c", "row": 2, "col": 4, "label_id": 11, "annotator": "default"},
        {"image_id": "mcr_c", "row": 0, "col": 0, "label_id": 3, "annotator": "default"},
    ]


def test_ingest_stages_one_part_per_group_each_planning_only_its_images(staged: Staged) -> None:
    assert {group: part.ingest.group for group, part in staged.parts.items()} == {
        "2008": "2008",
        "2009": "2009",
    }
    assert_copies_match_sources(
        staged,
        {
            image_id: (f"{PREFIX}images/{year}/{image_id}{ext}", data)
            for (year, image_id, ext), data in IMAGES.items()
        },
    )
    assert not (staged.stage / DATASET_BUCKET / "images").exists()
    for part in staged.parts.values():
        assert part.ingest.image_store.prefix == "images/moorea_labeled_corals/"
        assert part.ingest.source.uri == f"s3://{INGEST_BUCKET}/{PREFIX}"


def test_ingest_stages_the_curated_labels_and_taxonomy_pin_in_the_registry(
    staged: Staged,
) -> None:
    def label(label_id: int, name: str, ba_id: str | None, ba: str) -> dict[str, object]:
        return {
            "label_id": label_id,
            "name": name,
            "mermaid_benthic_attribute_id": ba_id,
            "mermaid_benthic_attribute": ba,
            "mermaid_growth_form": None,
            "mapping_source": "curated",
        }

    assert staged.registry.labels.to_pylist() == [
        label(3, "Acrop", "ba-acro", "Acropora"),
        label(8, "Sand", "ba-sand", "Sand"),
        label(11, "Porit", None, "porites"),
    ]
    assert staged.registry.ingest.taxonomy == Pin(
        name="mermaid-benthic", version=TAXONOMY_VERSION, manifest_sha256=staged.taxonomy_sha
    )
    assert_curated_label_mapping(staged.registry, DATASET)


def test_ingest_records_the_pool_ingest_command(staged: Staged) -> None:
    command = (
        f"segdata pool ingest moorea_labeled_corals --stage-dir {staged.stage}"
        f" --taxonomy-version {TAXONOMY_VERSION} --taxonomy-manifest-sha256 {staged.taxonomy_sha}"
    )
    assert {part.ingest.etl.command for part in staged.parts.values()} == {command}
    assert staged.registry.ingest.etl.command == command


def test_ingest_counts_an_unreadable_header_in_its_own_group_only(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    _ingested(s3, images={**IMAGES, ("2008", "mcr_a", ".jpg"): UNREADABLE})

    staged = stage_pool(DATASET, s3, repo, tmp_path)

    dropped = {group: part.ingest.stats.dropped for group, part in staged.parts.items()}
    assert dropped == {
        "2008": {"image_unreadable_header": 1},
        "2009": {"image_unreadable_header": 0},
    }
    assert [r["image_id"] for r in staged.rows("points")] == ["mcr_b", "mcr_c", "mcr_c"]


def test_the_release_drops_are_recorded_on_the_registry_and_counted_by_a_latest_build(
    s3: FakeS3, staged: Staged, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("segdata_spec.git.is_tracked", lambda _root, _path: True)
    publish_pool(s3, staged.stage)
    registry = staged.registry.ingest
    selection = repo / "moorea.yaml"
    selection.write_text(
        yaml.safe_dump(
            {
                "dataset": DATASET,
                "family": DATASET,
                "kind": "points",
                "policy": "latest",
                "taxonomy": Pin(
                    name="mermaid-benthic",
                    version=TAXONOMY_VERSION,
                    manifest_sha256=staged.taxonomy_sha,
                ).model_dump(),
                "label_mode": "identity",
                "source": {"type": "ingest-prefix", "citation": None, "license": None},
            }
        )
    )

    assert run_build(s3, tmp_path, selection) == 0

    assert registry.dropped == {"damaged_images": 2, "off_annotations": 13}
    assert registry.parts == {group: part.path.name for group, part in staged.parts.items()}
    (version,) = (staged.stage / DATASET_BUCKET / "datasets" / DATASET).iterdir()
    manifest = json.loads((version / "manifest.json").read_bytes())
    assert manifest["stats"]["dropped"] == {
        "damaged_images": 2,
        "image_unreadable_header": 0,
        "off_annotations": 13,
    }


def test_reingesting_changed_image_bytes_copies_them_to_a_crc_suffixed_key_only(
    s3: FakeS3, staged: Staged, tmp_path: Path
) -> None:
    publish_pool(s3, staged.stage)
    changed = jpeg(9, 9)
    s3.put(INGEST_BUCKET, PREFIX + "images/2008/mcr_a.jpg", changed)
    again = tmp_path / "again"
    args = ingest_args(DATASET, again, staged.taxonomy_sha)

    assert args.run(args, s3) == 0

    (part,) = (again / DATASET_BUCKET / "pool" / DATASET / "2008").iterdir()
    suffixed = f"2008/mcr_a~{crc8(changed)}.jpg"
    keys = {r["image_id"]: r["key"] for r in pq.read_table(part / "images.parquet").to_pylist()}
    assert keys == {"mcr_a": suffixed, "mcr_b": "2008/mcr_b.png"}
    copies = [json.loads(line) for line in (part / "copies.jsonl").read_text().splitlines()]
    assert [(c["src_key"], c["dst_key"]) for c in copies] == [
        (PREFIX + "images/2008/mcr_a.jpg", f"images/{DATASET}/{suffixed}")
    ]


def test_ingest_counts_a_point_outside_its_image_in_its_own_group_only(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    # mcr_c is 5 wide, so col 5 is outside it.
    _ingested(s3, [*ANNOTATIONS, ("2009", "mcr_c", ".jpg", 0, 5, "Sand", "sand")])

    staged = stage_pool(DATASET, s3, repo, tmp_path)

    dropped = {group: part.ingest.stats.dropped for group, part in staged.parts.items()}
    assert dropped == {
        "2008": {"image_unreadable_header": 0},
        "2009": {"image_unreadable_header": 0, "points_out_of_bounds": 1},
    }


def test_ingest_drops_an_image_whose_every_point_is_outside_it_and_plans_no_copy(
    repo: Path, tmp_path: Path
) -> None:
    s3 = FakeS3()
    # mcr_b is 6 wide and 4 high, so (4, 0) and (0, 6) are outside it.
    outside = [
        ("2008", "mcr_b", ".png", 4, 0, "Sand", "sand"),
        ("2008", "mcr_b", ".png", 0, 6, "Sand", "sand"),
    ]
    _ingested(s3, [a for a in ANNOTATIONS if a[1] != "mcr_b"] + outside)

    staged = stage_pool(DATASET, s3, repo, tmp_path)

    part = staged.parts["2008"]
    assert pq.read_table(part.path / "images.parquet").column("image_id").to_pylist() == ["mcr_a"]
    copies = (part.path / "copies.jsonl").read_text()
    assert "mcr_b" not in copies
    assert part.ingest.stats.dropped == {
        "image_unreadable_header": 0,
        "points_out_of_bounds": 2,
        "all_points_out_of_bounds": 1,
    }


def test_ingest_stages_no_part_for_a_group_whose_images_are_all_unreadable_and_exits_one(
    repo: Path, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    s3 = FakeS3()
    _ingested(s3, images={**IMAGES, ("2009", "mcr_c", ".jpg"): UNREADABLE})

    with caplog.at_level(logging.ERROR):
        staged = stage_pool(DATASET, s3, repo, tmp_path, status=1)

    assert list(staged.parts) == ["2008"]
    assert "2009" in caplog.text
    assert "'image_unreadable_header': 1" in caplog.text


def test_reingesting_a_published_prefix_stages_nothing(
    s3: FakeS3, staged: Staged, tmp_path: Path
) -> None:
    publish_pool(s3, staged.stage)
    again = tmp_path / "again"

    args = ingest_args(DATASET, again, staged.taxonomy_sha)
    assert args.run(args, s3) == 0

    assert [p for p in again.rglob("*") if p.is_file()] == []
