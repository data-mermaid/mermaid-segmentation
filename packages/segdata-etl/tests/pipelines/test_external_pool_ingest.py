"""``kedro run --pipelines=<family>_pool_ingest`` from a fake ingest prefix into a local stage.

The staging every family shares (parts per group, the registry, the recorded command, reingests,
emptied groups) is tested once, on Moorea; Catlin and Pacific cover the points refusals and Benthos
the dense path of masks.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import yaml
from datasets.conftest import (
    INGEST_BUCKET,
    Staged,
    _jsonl,
    assert_copies_match_sources,
    assert_curated_label_mapping,
    crc8,
    ingest_manifest_bytes,
    ingested_etag,
    jpeg,
    make_repo,
    mask_png,
    no_mask,
    open_staged,
    png,
    probed_columns,
)
from ingest.raw_trees import (
    CATLIN_CSV_HEADER,
    PACIFIC_EVAL_ANN,
    PACIFIC_LABELMAP,
    PACIFIC_SITES,
    add_moorea_image,
    jpg_bytes,
    write_benthos_raw,
    write_catlin_tree,
    write_pacific_subset,
)
from kedro_run import run_pipeline, unwrapped
from pool.test_seed import publish_pool
from s3_fake import FakeS3
from taxonomy_fixtures import TAXONOMY_VERSION, publish_fixture_taxonomy

from segdata_etl import cli
from segdata_etl.catalog_datasets import (
    CuratedLabelMapDataset,
    IngestedPrefixDataset,
    PoolFamilyStateDataset,
)
from segdata_etl.pipelines.external_pool_ingest.nodes import EmptiedGroups
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState
from segdata_spec.manifest import Pin

DIRTY_GIT = GitState(sha="abc1234", dirty=True, pushed=True)
UNREADABLE = b"not an image"


def _parquet(frame: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    frame.to_parquet(buf, index=False)
    return buf.getvalue()


def _put_prefix(s3: FakeS3, prefix: str, files: dict[str, bytes]) -> None:
    for name, data in files.items():
        s3.put(INGEST_BUCKET, prefix + name, data)


CATLIN = "catlin_seaview"
CATLIN_PREFIX = "external_validation_datasets/catlin_seaview/"
CATLIN_CLASSES = {"unlabeled": 0, "Acropora digitate": 5, "Loose Substrate: Sand": 9, "Water": 12}
CatlinAnnotation = tuple[str, str, int, int, str]
CATLIN_ANNOTATIONS: list[CatlinAnnotation] = [
    ("ATL", "1001", 1, 2, "Acropora digitate"),
    ("ATL", "1001", 3, 4, "Loose Substrate: Sand"),
    ("ATL", "1002", 0, 0, "Acropora digitate"),
    ("PAC_USA", "2001", 2, 1, "Water"),
]


def _catlin_ingested(s3: FakeS3, annotations: list[CatlinAnnotation] = CATLIN_ANNOTATIONS) -> None:
    """Write a Catlin-shaped ingest prefix into ``s3``: regions ATL and PAC_USA."""
    columns = ["region", "image_id", "row", "col", "source_label_name"]
    files = {
        "manifest.json": ingest_manifest_bytes(CATLIN, {"damaged_images": 2}),
        "classes.json": json.dumps(CATLIN_CLASSES).encode(),
        "catlin_seaview_annotations.parquet": _parquet(pd.DataFrame(annotations, columns=columns)),
        "images/ATL/1001.jpg": jpeg(7, 5),
        "images/ATL/1002.jpg": jpeg(6, 4),
        "images/PAC_USA/2001.jpg": jpeg(5, 3),
    }
    _put_prefix(s3, CATLIN_PREFIX, files)


MOOREA = "moorea_labeled_corals"
MOOREA_PREFIX = "external_validation_datasets/moorea_labeled_corals/"
MOOREA_CLASSES = {"unlabeled": 0, "Acrop": 3, "Sand": 8, "Porit": 11}
# (year, image_id, ext) -> bytes
MOOREA_IMAGES = {
    ("2008", "mcr_a", ".jpg"): jpeg(7, 5),
    ("2008", "mcr_b", ".png"): png(6, 4),
    ("2009", "mcr_c", ".jpg"): jpeg(5, 3),
}
MOOREA_ANNOTATIONS = [
    ("2008", "mcr_a", ".jpg", 1, 2, "Acrop", "ACROP"),
    ("2008", "mcr_b", ".png", 3, 5, "Sand", "sand"),
    ("2009", "mcr_c", ".jpg", 2, 4, "Porit", "Porit"),
    ("2009", "mcr_c", ".jpg", 0, 0, "Acrop", "acrop"),
]


def _moorea_ingested(s3: FakeS3, images: dict[tuple[str, str, str], bytes] = MOOREA_IMAGES) -> None:
    """Write a Moorea-shaped ingest prefix into ``s3``; ``images`` replaces the image bytes."""
    columns = ["year", "image_id", "image_ext", "row", "col", "source_label_name", "raw_label_name"]
    files = {
        "manifest.json": ingest_manifest_bytes(
            MOOREA, {"damaged_images": 2, "off_annotations": 13}
        ),
        "classes.json": json.dumps(MOOREA_CLASSES).encode(),
        "moorea_labeled_corals_annotations.parquet": _parquet(
            pd.DataFrame(MOOREA_ANNOTATIONS, columns=columns)
        ),
    }
    for (year, image_id, ext), data in images.items():
        files[f"images/{year}/{image_id}{ext}"] = data
    _put_prefix(s3, MOOREA_PREFIX, files)


PACIFIC = "pacific_labeled_corals"
PACIFIC_PREFIX = "external_validation_datasets/pacific_labeled_corals/"
PACIFIC_CLASSES = {"unlabeled": 0, "Acropora": 2, "Bare substrate": 5, "Pocillopora": 7}
PACIFIC_ANNOTATORS = ["archived", "host", *(f"visitor{i}" for i in range(1, 6))]
# (site, subset, image_id, ext) -> bytes
PACIFIC_IMAGES = {
    ("heron_reef", "reference", "ref_1", ".JPG"): jpeg(7, 5),
    ("heron_reef", "evaluation", "ev_1", ".jpg"): jpeg(6, 4),
}
NA = None
# site, subset, raw_imageid, image_id, image_ext, row, col, archived, host, visitor1..visitor5
PacificAnnotation = tuple[object, ...]
PACIFIC_ANNOTATIONS: list[PacificAnnotation] = [
    ("heron_reef", "reference", 11, "ref_1", ".JPG", 1, 2, "Acropora", NA, NA, NA, NA, NA, NA),
    ("heron_reef", "evaluation", 4, "ev_1", ".jpg", 0, 3, "Acropora", NA, NA, NA, NA, NA, NA),
]


def _pacific_ingested(
    s3: FakeS3, annotations: list[PacificAnnotation] = PACIFIC_ANNOTATIONS
) -> None:
    """Write a Pacific-shaped ingest prefix into ``s3``: one site, two subsets."""
    columns = ["site", "subset", "raw_imageid", "image_id", "image_ext", "row", "col"]
    frame = pd.DataFrame(annotations, columns=[*columns, *PACIFIC_ANNOTATORS]).astype(
        {"raw_imageid": "int64", **dict.fromkeys(PACIFIC_ANNOTATORS, "string")}
    )
    files = {
        "manifest.json": ingest_manifest_bytes(PACIFIC),
        "classes.json": json.dumps(PACIFIC_CLASSES).encode(),
        "pacific_labeled_corals_annotations.parquet": _parquet(frame),
    }
    for (site, subset, image_id, ext), data in PACIFIC_IMAGES.items():
        files[f"images/{site}/{subset}/{image_id}{ext}"] = data
    _put_prefix(s3, PACIFIC_PREFIX, files)


BENTHOS = "benthos_yuval"
BENTHOS_PREFIX = "external_validation_datasets/benthos_yuval/"
BENTHOS_CLASSES = {"unlabeled": 0, "algae": 1, "coral": 3, "sand": 4}
# RS24/0_0 holds {0: 5, 1: 7, 3: 4} pixels.
MASK_RS24_0_0 = np.array([[0, 0, 0, 0], [0, 1, 1, 1], [1, 1, 1, 1], [3, 3, 3, 3]])
# (site, stem) -> (image width, image height, mask array)
TILES = {
    ("RS24", "0_0"): (4, 4, MASK_RS24_0_0),
    ("RS24", "0_4"): (4, 2, np.ones((2, 4))),
    ("CR_DoubleWreck", "0_0"): (3, 3, np.full((3, 3), 3)),
}
BENTHOS_ANNOTATIONS = [
    ("RS24", "0_0", "unlabeled", 4, 4),
    ("RS24", "0_0", "algae", 4, 4),
    ("RS24", "0_0", "coral", 4, 4),
    ("RS24", "0_4", "algae", 2, 4),
    ("CR_DoubleWreck", "0_0", "coral", 3, 3),
]


def _benthos_ingested(
    s3: FakeS3, masks: dict[tuple[str, str], np.ndarray | None] | None = None
) -> None:
    """Write a Benthos-shaped prefix; ``masks`` overrides a tile's mask, None drops it."""
    columns = ["site", "image_id", "source_label_name", "tile_height", "tile_width"]
    files = {
        "manifest.json": ingest_manifest_bytes(BENTHOS),
        "classes.json": json.dumps(BENTHOS_CLASSES).encode(),
        "benthos_yuval_annotations.parquet": _parquet(
            pd.DataFrame(BENTHOS_ANNOTATIONS, columns=columns)
        ),
    }
    overrides = masks or {}
    for (site, stem), (width, height, default) in TILES.items():
        files[f"images/{site}/{stem}.png"] = png(width, height)
        mask = overrides.get((site, stem), default)
        if mask is not None:
            files[f"labels/{site}/{stem}.png"] = mask_png(mask)
    _put_prefix(s3, BENTHOS_PREFIX, files)


INGESTED: dict[str, Callable[[FakeS3], None]] = {
    CATLIN: _catlin_ingested,
    BENTHOS: _benthos_ingested,
}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    client = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: client)
    return client


def _run(family: str, stage: Path, taxonomy_sha: str) -> None:
    """Run ``<family>_pool_ingest`` into ``stage``, with the cache next to it."""
    params = {
        "stage_dir": str(stage),
        "cache_dir": str(stage.parent / "cache"),
        "taxonomy_version": TAXONOMY_VERSION,
        "taxonomy_manifest_sha256": taxonomy_sha,
        "workers": 2,
    }
    run_pipeline(f"{family}_pool_ingest", params)


def _stage(family: str, s3: FakeS3, repo: Path, tmp_path: Path) -> Staged:
    """Publish the fixture taxonomy, run ``family``'s pipeline into ``tmp_path/stage``, open it."""
    stage = tmp_path / "stage"
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    _run(family, stage, taxonomy_sha)
    return open_staged(stage, family, taxonomy_sha)


@pytest.fixture
def moorea(s3: FakeS3, repo: Path, tmp_path: Path) -> Staged:
    _moorea_ingested(s3)
    return _stage(MOOREA, s3, repo, tmp_path)


def test_each_part_holds_its_group_and_plans_copies_of_its_own_images_only(
    moorea: Staged,
) -> None:
    assert {group: part.ingest.group for group, part in moorea.parts.items()} == {
        "2008": "2008",
        "2009": "2009",
    }
    assert {
        group: [(p["image_id"], p["row"], p["col"]) for p in part.points.to_pylist()]
        for group, part in moorea.parts.items()
        if part.points
    } == {
        "2008": [("mcr_a", 1, 2), ("mcr_b", 3, 5)],
        "2009": [("mcr_c", 2, 4), ("mcr_c", 0, 0)],
    }
    assert_copies_match_sources(
        moorea,
        {
            image_id: (f"{MOOREA_PREFIX}images/{year}/{image_id}{ext}", data)
            for (year, image_id, ext), data in MOOREA_IMAGES.items()
        },
    )
    assert not (moorea.stage / DATASET_BUCKET / "images").exists()
    for part in moorea.parts.values():
        assert part.ingest.image_store.prefix == "images/moorea_labeled_corals/"
        assert part.ingest.source.uri == f"s3://{INGEST_BUCKET}/{MOOREA_PREFIX}"


def test_image_rows_come_from_the_probed_objects_with_the_sniffed_extension(
    moorea: Staged,
) -> None:
    def row(year: str, image_id: str, ext: str, media: str, w: int, h: int) -> dict[str, object]:
        data = MOOREA_IMAGES[(year, image_id, f".{ext}")]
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

    assert sorted(moorea.rows("images"), key=lambda r: r["image_id"]) == [
        row("2008", "mcr_a", "jpg", "image/jpeg", 7, 5),
        row("2008", "mcr_b", "png", "image/png", 6, 4),
        row("2009", "mcr_c", "jpg", "image/jpeg", 5, 3),
    ]


def test_image_attrs_are_staged_as_sorted_key_json(s3: FakeS3, repo: Path, tmp_path: Path) -> None:
    _pacific_ingested(s3)

    staged = _stage(PACIFIC, s3, repo, tmp_path)

    assert {r["image_id"]: r["attrs"] for r in staged.rows("images")} == {
        "ev_1": '{"raw_imageid": 4, "subset": "evaluation"}',
        "ref_1": '{"raw_imageid": 11, "subset": "reference"}',
    }


def test_the_registry_holds_the_curated_labels_and_the_taxonomy_pin(moorea: Staged) -> None:
    def label(label_id: int, name: str, ba_id: str | None, ba: str) -> dict[str, object]:
        return {
            "label_id": label_id,
            "name": name,
            "mermaid_benthic_attribute_id": ba_id,
            "mermaid_benthic_attribute": ba,
            "mermaid_growth_form": None,
            "mapping_source": "curated",
        }

    assert moorea.registry.labels.to_pylist() == [
        label(3, "Acrop", "ba-acro", "Acropora"),
        label(8, "Sand", "ba-sand", "Sand"),
        label(11, "Porit", None, "porites"),
    ]
    assert moorea.registry.ingest.taxonomy == Pin(
        name="mermaid-benthic", version=TAXONOMY_VERSION, manifest_sha256=moorea.taxonomy_sha
    )
    assert_curated_label_mapping(moorea.registry, MOOREA)


def test_the_release_drops_are_recorded_on_the_registry_and_counted_by_a_latest_build(
    s3: FakeS3, moorea: Staged, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("segdata_spec.git.is_tracked", lambda _root, _path: True)
    publish_pool(s3, moorea.stage)
    registry = moorea.registry.ingest
    selection = repo / "moorea.yaml"
    selection.write_text(
        yaml.safe_dump(
            {
                "dataset": MOOREA,
                "family": MOOREA,
                "kind": "points",
                "policy": "latest",
                "taxonomy": Pin(
                    name="mermaid-benthic",
                    version=TAXONOMY_VERSION,
                    manifest_sha256=moorea.taxonomy_sha,
                ).model_dump(),
                "label_mode": "identity",
                "source": {"type": "ingest-prefix", "citation": None, "license": None},
            }
        )
    )

    params = {
        "selection": "moorea.yaml",
        "stage_dir": str(moorea.stage),
        "cache_dir": str(tmp_path / "cache"),
    }
    run_pipeline("version_build", params)

    assert registry.dropped == {"damaged_images": 2, "off_annotations": 13}
    assert registry.parts == {group: part.path.name for group, part in moorea.parts.items()}
    (version,) = (moorea.stage / DATASET_BUCKET / "datasets" / MOOREA).iterdir()
    manifest = json.loads((version / "manifest.json").read_bytes())
    assert manifest["stats"]["dropped"] == {
        "damaged_images": 2,
        "image_unreadable_header": 0,
        "off_annotations": 13,
    }


def test_the_recorded_command_is_the_run_line_less_workers_and_cache(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    _catlin_ingested(s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "stage"

    _run(CATLIN, stage, taxonomy_sha)

    commands = {json.loads(p.read_bytes())["etl"]["command"] for p in stage.rglob("ingest.json")}
    assert commands == {
        "kedro run --pipelines=catlin_seaview_pool_ingest --params=stage_dir="
        f"{stage},taxonomy_manifest_sha256={taxonomy_sha},taxonomy_version={TAXONOMY_VERSION}"
    }


def test_reingesting_changed_image_bytes_copies_them_to_a_crc_suffixed_key_only(
    s3: FakeS3, moorea: Staged, tmp_path: Path
) -> None:
    publish_pool(s3, moorea.stage)
    changed = jpeg(9, 9)
    s3.put(INGEST_BUCKET, MOOREA_PREFIX + "images/2008/mcr_a.jpg", changed)
    again = tmp_path / "again" / "stage"

    _run(MOOREA, again, moorea.taxonomy_sha)

    (part,) = (again / DATASET_BUCKET / "pool" / MOOREA / "2008").iterdir()
    suffixed = f"2008/mcr_a~{crc8(changed)}.jpg"
    keys = {r["image_id"]: r["key"] for r in pq.read_table(part / "images.parquet").to_pylist()}
    assert keys == {"mcr_a": suffixed, "mcr_b": "2008/mcr_b.png"}
    assert [(c["src_key"], c["dst_key"]) for c in _jsonl(part / "copies.jsonl")] == [
        (MOOREA_PREFIX + "images/2008/mcr_a.jpg", f"images/{MOOREA}/{suffixed}")
    ]


def test_reingesting_changed_mask_bytes_stages_them_at_a_crc_suffixed_mask_key_only(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    _benthos_ingested(s3)
    first = _stage(BENTHOS, s3, repo, tmp_path)
    publish_pool(s3, first.stage)
    # The same labels as MASK_RS24_0_0 in other places, so the mask still passes the dense check.
    changed = mask_png(MASK_RS24_0_0[::-1])
    s3.put(INGEST_BUCKET, BENTHOS_PREFIX + "labels/RS24/0_0.png", changed)
    again = tmp_path / "again" / "stage"

    _run(BENTHOS, again, first.taxonomy_sha)

    (part,) = (again / DATASET_BUCKET / "pool" / BENTHOS / "RS24").iterdir()
    rows = {r["image_id"]: r for r in pq.read_table(part / "images.parquet").to_pylist()}
    suffixed = f"RS24/RS24_0_0~{crc8(changed)}_mask.png"
    assert {i: (r["key"], r["mask_key"]) for i, r in rows.items()} == {
        "RS24_0_0": ("RS24/RS24_0_0.png", suffixed),
        "RS24_0_4": ("RS24/RS24_0_4.png", "RS24/RS24_0_4_mask.png"),
    }
    assert (again / DATASET_BUCKET / "images/benthos_yuval" / suffixed).read_bytes() == changed
    assert [u["dst_key"] for u in _jsonl(part / "uploads.jsonl")] == [
        f"images/benthos_yuval/{suffixed}"
    ]
    assert not (part / "copies.jsonl").exists()
    staged_images = again / DATASET_BUCKET / "images"
    assert sorted(p.name for p in staged_images.rglob("*") if p.is_file()) == [
        PurePosixPath(suffixed).name
    ]


def test_reingesting_a_published_prefix_stages_nothing(
    s3: FakeS3, moorea: Staged, tmp_path: Path
) -> None:
    publish_pool(s3, moorea.stage)
    again = tmp_path / "again" / "stage"

    _run(MOOREA, again, moorea.taxonomy_sha)

    assert [p for p in again.rglob("*") if p.is_file()] == []


def test_a_group_whose_images_are_all_unreadable_fails_the_run_after_the_others_are_staged(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    _moorea_ingested(s3, {**MOOREA_IMAGES, ("2009", "mcr_c", ".jpg"): UNREADABLE})
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "stage"

    with pytest.raises(EmptiedGroups, match=r"2009.*'image_unreadable_header': 1"):
        _run(MOOREA, stage, taxonomy_sha)

    assert list(open_staged(stage, MOOREA, taxonomy_sha).parts) == ["2008"]


@pytest.mark.parametrize("family", sorted(INGESTED))
def test_an_unpublishable_tree_is_refused_before_the_ingest_prefix_is_read(
    family: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    INGESTED[family](s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: DIRTY_GIT)
    s3.calls.clear()
    stage = tmp_path / "stage"

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        _run(family, stage, taxonomy_sha)

    assert isinstance(unwrapped(caught.value), PublishRefused)
    assert [call for call in s3.calls if call[1] == INGEST_BUCKET] == []
    assert not stage.exists()


@pytest.mark.parametrize("family", sorted(INGESTED))
def test_each_shared_load_runs_once_per_run(
    family: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    INGESTED[family](s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    loaded: list[str] = []
    for cls in (IngestedPrefixDataset, CuratedLabelMapDataset, PoolFamilyStateDataset):
        original = cls.load

        def counting(
            self: Any, original: Callable[..., Any] = original, name: str = cls.__name__
        ) -> Any:
            loaded.append(name)
            return original(self)

        monkeypatch.setattr(cls, "load", counting)

    _run(family, tmp_path / "stage", taxonomy_sha)

    assert sorted(loaded) == [
        "CuratedLabelMapDataset",
        "IngestedPrefixDataset",
        "PoolFamilyStateDataset",
    ]


@pytest.mark.parametrize(
    ("family", "ingest", "message"),
    [
        (
            CATLIN,
            lambda s3: _catlin_ingested(
                s3, [*CATLIN_ANNOTATIONS, ("ATL", "1002", 1, 1, "Not a class")]
            ),
            "Not a class",
        ),
        (
            CATLIN,
            lambda s3: _catlin_ingested(s3, [*CATLIN_ANNOTATIONS, ("ATL", "1003", 1, 1, "Water")]),
            "1003",
        ),
        (
            PACIFIC,
            lambda s3: _pacific_ingested(
                s3,
                [
                    *PACIFIC_ANNOTATIONS,
                    ("heron_reef", "evaluation", 11, "ref_1", ".JPG", 3, 3, "Acropora") + (NA,) * 6,
                ],
            ),
            "evaluation",
        ),
    ],
    ids=["catlin-label-not-in-classes", "catlin-image-object-missing", "pacific-other-subset"],
)
def test_inconsistent_annotations_are_refused_before_staging(
    family: str,
    ingest: Callable[[FakeS3], None],
    message: str,
    s3: FakeS3,
    repo: Path,
    tmp_path: Path,
) -> None:
    ingest(s3)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "stage"

    with pytest.raises(ValueError, match=message):
        _run(family, stage, taxonomy_sha)

    assert not stage.exists()


@pytest.fixture
def benthos(s3: FakeS3, repo: Path, tmp_path: Path) -> Staged:
    _benthos_ingested(s3)
    return _stage(BENTHOS, s3, repo, tmp_path)


def _benthos_file(s3: FakeS3, name: str) -> bytes:
    return s3.objects[(INGEST_BUCKET, BENTHOS_PREFIX + name)]


def test_dense_parts_plan_tile_copies_and_stage_each_mask_for_upload(
    s3: FakeS3, benthos: Staged
) -> None:
    assert {part.ingest.kind for part in benthos.parts.values()} == {"dense"}
    assert {part.points for part in benthos.parts.values()} == {None}
    assert_copies_match_sources(
        benthos,
        {
            f"{site}_{stem}": (
                f"{BENTHOS_PREFIX}images/{site}/{stem}.png",
                _benthos_file(s3, f"images/{site}/{stem}.png"),
            )
            for site, stem in TILES
        },
    )
    uploads: dict[str, list[dict[str, Any]]] = {}
    for site, stem in sorted(TILES):
        mask = _benthos_file(s3, f"labels/{site}/{stem}.png")
        key = f"images/benthos_yuval/{site}/{site}_{stem}_mask.png"
        assert (benthos.stage / DATASET_BUCKET / key).read_bytes() == mask
        uploads.setdefault(site, []).append(
            {
                "local_path": f"{DATASET_BUCKET}/{key}",
                "dst_bucket": DATASET_BUCKET,
                "dst_key": key,
                "size": len(mask),
                "crc64nvme": probed_columns(mask)["crc64nvme"],
                "content_type": "image/png",
            }
        )
    assert {group: part.uploads for group, part in benthos.parts.items()} == uploads


def test_a_tile_with_an_unreadable_header_is_dropped_with_its_mask_and_counted(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    _benthos_ingested(s3)
    s3.put(INGEST_BUCKET, BENTHOS_PREFIX + "images/RS24/0_4.png", UNREADABLE)

    staged = _stage(BENTHOS, s3, repo, tmp_path)

    part = staged.parts["RS24"]
    assert part.ingest.stats.dropped == {"image_unreadable_header": 1}
    assert [r["image_id"] for r in part.images.to_pylist()] == ["RS24_0_0"]
    assert not (
        staged.stage / DATASET_BUCKET / "images/benthos_yuval/RS24/RS24_0_4_mask.png"
    ).exists()
    assert [r["dst_key"] for r in part.uploads] == ["images/benthos_yuval/RS24/RS24_0_0_mask.png"]
    assert part.label_counts is not None
    assert part.label_counts.to_pylist() == [
        {"image_id": "RS24_0_0", "label_id": 1, "n": 7},
        {"image_id": "RS24_0_0", "label_id": 3, "n": 4},
    ]


@pytest.mark.parametrize(
    ("masks", "extra", "message"),
    [
        ({("RS24", "0_4"): np.full((2, 4), 2)}, {}, r"RS24_0_4.*\[2\]"),
        ({("RS24", "0_4"): None}, {}, "labels/RS24/0_4.png"),
        (
            {},
            {"labels/RS24/9_9.png": mask_png(np.ones((4, 4)))},
            r"benthos masks.*unexpected \['labels/RS24/9_9.png'\]",
        ),
    ],
    ids=["mask-value-not-a-label", "mask-missing", "mask-with-no-tile"],
)
def test_a_bad_mask_is_refused_before_anything_is_staged(
    masks: dict[tuple[str, str], np.ndarray | None],
    extra: dict[str, bytes],
    message: str,
    s3: FakeS3,
    repo: Path,
    tmp_path: Path,
) -> None:
    _benthos_ingested(s3, masks)
    _put_prefix(s3, BENTHOS_PREFIX, extra)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "stage"

    with pytest.raises(ValueError, match=message):
        _run(BENTHOS, stage, taxonomy_sha)

    assert not stage.exists()


def _ingest_then_pool(
    name: str, raw: Path, s3: FakeS3, repo: Path, tmp_path: Path, *workdir_flags: str
) -> Staged:
    """``segdata ingest`` ``raw``, then run the pool ingest on that prefix.

    Asserts every staged part carries the ingest's licence and citation and no drop; returns
    what the pool ingest staged.
    """
    argv = ["ingest", name, "--data-dir", str(raw), "--workers", "2", *workdir_flags]
    args = cli.build_parser().parse_args(argv)
    assert args.run(args, s3) == 0
    staged = _stage(name, s3, repo, tmp_path)
    for part in staged.parts.values():
        assert part.ingest.stats.dropped == {"image_unreadable_header": 0}
        assert part.ingest.source.license
        assert part.ingest.source.citation
    return staged


def test_catlin_round_trip_records_the_ingest_source_and_damaged_image_count(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    jpg = jpg_bytes(64)
    raw = write_catlin_tree(
        tmp_path / "raw",
        {
            "ATL": f"{CATLIN_CSV_HEADER}\n1,10,3,Sand\n2,5,6,Sand\n",
            "PAC_AUS": f"{CATLIN_CSV_HEADER}\n7,1,2,Sand\n8,4,4,Sand\n",
        },
        # ATL/2 is truncated and PAC_AUS/8 has no file.
        {"ATL/1": jpg, "ATL/2": jpg[: len(jpg) // 2], "PAC_AUS/7": jpg},
    )

    staged = _ingest_then_pool(CATLIN, raw, s3, repo, tmp_path, "--workdir", str(tmp_path / "work"))

    assert staged.registry.ingest.dropped == {"damaged_images": 2}


def test_moorea_round_trip_records_the_ingest_source_damaged_images_and_off_points(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    raw = tmp_path / "raw"
    add_moorea_image(raw, "2008", "good.jpg", ["1;1;Sand", "2;2;OFF", "3;3;Off"])
    bad = jpg_bytes()
    add_moorea_image(raw, "2008", "bad.jpg", ["2;2;Coral"], bad[: len(bad) // 2])

    staged = _ingest_then_pool(MOOREA, raw, s3, repo, tmp_path)

    assert staged.registry.ingest.dropped == {"damaged_images": 1, "off_annotations": 2}


def test_pacific_round_trip_records_the_ingest_source_and_both_annotation_drop_counts(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    raw = tmp_path / "raw"
    # One heron_reef evaluation row has labelid 99 (in no labelmap), another imageid 5 (in no
    # imagemap).
    planted = PACIFIC_EVAL_ANN + "1,10,20,1,2,3,,,,\n" + "1,2,2,99,,,,,,\n" + "5,1,1,1,,,,,,\n"
    for site in PACIFIC_SITES:
        (raw / site).mkdir(parents=True)
        (raw / site / "labelmap.txt").write_text(PACIFIC_LABELMAP)
        for subset in ("reference", "evaluation"):
            write_pacific_subset(
                raw,
                site,
                subset,
                imagemap=f"imageid,imagefile\n1,{site}_{subset}.JPG\n",
                annotations=planted if (site, subset) == ("heron_reef", "evaluation") else None,
            )

    staged = _ingest_then_pool(PACIFIC, raw, s3, repo, tmp_path)

    assert staged.registry.ingest.dropped == {
        "annotations_unknown_archived": 1,
        "annotations_unmapped_imageid": 1,
    }


def test_benthos_round_trip_records_the_ingest_source_and_no_drops(
    s3: FakeS3, repo: Path, tmp_path: Path
) -> None:
    raw = write_benthos_raw(
        tmp_path / "raw", rs24_mask=np.array([[1, 2, 2, 1], [1, 1, 2, 2]], dtype=np.uint8)
    )

    _ingest_then_pool(BENTHOS, raw, s3, repo, tmp_path, "--workdir", str(tmp_path / "work"))
