"""``kedro run --pipelines=<dataset>_pool_ingest`` from a faked Hugging Face hub into a local stage.

The staging both datasets share is tested once, on Coralscapes V2; the checks that run before any
Hugging Face call and the datasets' recorded sources are tested on both.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pyarrow as pa
import pytest
from datasets.conftest import (
    Part,
    Staged,
    _open_part,
    crc8,
    jpeg,
    make_repo,
    open_staged,
    png,
)
from datasets.hf_helpers import FakeHub, image_col, install_hub, mask_png, write_shard
from kedro_run import run_pipeline, unwrapped
from PIL import Image
from pool.test_seed import publish_pool
from s3_fake import FakeS3, crc64nvme
from taxonomy_fixtures import CLEAN_GIT, TAXONOMY_VERSION, publish_fixture_taxonomy

from segdata_etl.catalog_datasets import (
    CuratedLabelMapDataset,
    HfShards,
    HfShardsDataset,
    HfStagedIngestDataset,
    HfStagingPlan,
    PoolFamilyStateDataset,
    ShardObject,
    StagingPlan,
)
from segdata_etl.common.copy_plan import StagedFile
from segdata_etl.common.s3_objects import SourceChanged
from segdata_etl.datasets import coralscapes_v2, ucsd_mosaics
from segdata_etl.datasets.hf_dense import DenseSource
from segdata_etl.pipelines.external_pool_ingest.nodes import EmptiedGroups
from segdata_etl.pipelines.hf_dense_pool_ingest.nodes import read_rows
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState

DIRTY_GIT = GitState(sha="abc1234", dirty=True, pushed=True)
NO_DROPS = {"image_unreadable_header": 0, "mask_invalid": 0}

CORALSCAPES = coralscapes_v2.DATASET
# Label 1 resolves in the fixture taxonomy, 2 and 9 have no target and 7 targets a name the taxonomy
# lacks.
CORALSCAPES_CSV = (
    "label_id,name,mermaid_benthic_attribute\n1,alpha,hard coral\n2,beta,\n7,gamma,unobtainium\n"
    "9,delta,\n"
)
ID2LABEL = {"1": "alpha", "2": "beta", "7": "gamma", "9": "delta"}
# 4x3 mask: label 0 x5, label 2 x4, label 7 x3.
PIXELS = [0, 0, 0, 0, 0, 2, 2, 2, 2, 7, 7, 7]
IMG_A = jpeg(4, 3)
IMG_B = png(3, 2)
MASK = mask_png(PIXELS, 4, 3)
MASK_B = mask_png([1] * 6, 3, 2)
GIF = b"GIF89a-not-supported"
TRAIN_SHARD = "instances/train-00000-of-00001.parquet"

UCSD = ucsd_mosaics.DATASET
UCSD_CSV = "label_id,name,mermaid_benthic_attribute\n1,Acropora (branching),acropora\n2,Fungia,\n"
CLASSES = [
    {"id": 1, "raw_legend_id": 0, "name": "Acropora (branching)", "color_rgb": []},
    {"id": 2, "raw_legend_id": 1, "name": "Fungia", "color_rgb": []},
]
UCSD_IMG = jpeg(2, 2)
UCSD_MASK = mask_png([0, 1, 2, 2], 2, 2)


def coralscapes_shard(
    stems: list[str], images: list[bytes], masks: list[bytes], site: str = "s1"
) -> dict[str, pa.Array]:
    return {
        "image": image_col(images),
        "label": image_col(masks),
        "instance_ids": image_col([b"INSTANCE-" + s.encode() for s in stems]),
        "stem": pa.array(stems),
        "site": pa.array([site] * len(stems)),
    }


def default_shards() -> dict[str, dict[str, pa.Array]]:
    """A train shard holding ``a1``, a test shard holding ``b1``, and a parquet outside the config."""
    return {
        TRAIN_SHARD: coralscapes_shard(["a1"], [IMG_A], [MASK]),
        "instances/test-00000-of-00001.parquet": coralscapes_shard(["b1"], [IMG_B], [MASK_B], "s2"),
        "data/train-00000-of-00001.parquet": coralscapes_shard(["ignored"], [IMG_A], [MASK]),
    }


def with_train(
    stems: list[str], images: list[bytes], masks: list[bytes]
) -> dict[str, dict[str, pa.Array]]:
    """The default shards with the train shard replaced by these rows."""
    return {**default_shards(), TRAIN_SHARD: coralscapes_shard(stems, images, masks)}


def ucsd_shards() -> dict[str, dict[str, pa.Array]]:
    return {
        "data/fr3-00000-of-00001.parquet": {
            "image": image_col([UCSD_IMG]),
            "label": image_col([UCSD_MASK]),
            "filename": pa.array(["a.jpg"]),
            "site": pa.array(["FR3"]),
            "original_split": pa.array(["train"]),
        }
    }


@dataclass(frozen=True)
class HfFixture:
    """A dense dataset's fixture vocabulary, curated CSV and default shards."""

    vocabulary: tuple[str, Any]
    curated_csv: str
    shards: Callable[[], dict[str, dict[str, pa.Array]]]


FIXTURES = {
    CORALSCAPES: HfFixture(("id2label.json", ID2LABEL), CORALSCAPES_CSV, default_shards),
    UCSD: HfFixture(("classes.json", CLASSES), UCSD_CSV, ucsd_shards),
}


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    client = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: client)
    return client


def _hub(
    dataset: str,
    monkeypatch: pytest.MonkeyPatch,
    hub_dir: Path,
    shards: dict[str, dict[str, pa.Array]] | None = None,
) -> FakeHub:
    fixture = FIXTURES[dataset]
    return install_hub(
        monkeypatch,
        hub_dir,
        vocabulary=fixture.vocabulary,
        curated_csv=(dataset, fixture.curated_csv),
        shards=fixture.shards() if shards is None else shards,
    )


def _run(dataset: str, stage: Path, taxonomy_sha: str) -> None:
    """Run ``<dataset>_pool_ingest`` into ``stage``, with the cache next to it."""
    params = {
        "stage_dir": str(stage),
        "cache_dir": str(stage.parent / "cache"),
        "taxonomy_version": TAXONOMY_VERSION,
        "taxonomy_manifest_sha256": taxonomy_sha,
        "workers": 2,
    }
    run_pipeline(f"{dataset}_pool_ingest", params)


def _stage(
    dataset: str,
    s3: FakeS3,
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    shards: dict[str, dict[str, pa.Array]] | None = None,
) -> Staged:
    """Install the hub, publish the fixture taxonomy, run into ``tmp_path/stage``, open it."""
    _hub(dataset, monkeypatch, tmp_path / "hub", shards)
    stage = tmp_path / "stage"
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    _run(dataset, stage, taxonomy_sha)
    return open_staged(stage, dataset, taxonomy_sha)


def _train_part(stage: Path) -> Part:
    """The one staged train part of ``stage``; a reingest of unchanged labels stages no registry."""
    (path,) = (stage / DATASET_BUCKET / "pool" / CORALSCAPES / "train").iterdir()
    return _open_part(path)


def _rows(part: Part) -> dict[str, dict[str, Any]]:
    return {r["image_id"]: r for r in part.images.to_pylist()}


def _images_root(stage: Path, dataset: str = CORALSCAPES) -> Path:
    return stage / DATASET_BUCKET / "images" / dataset


def _staged_images(stage: Path) -> list[str]:
    root = _images_root(stage)
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _red_jpeg(width: int, height: int) -> bytes:
    """A JPEG of the fixture size whose bytes differ from the fixture's."""
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 10, 10)).save(buf, format="JPEG")
    return buf.getvalue()


def test_each_split_becomes_a_dense_part_of_its_rows_with_fields_from_the_bytes(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = _hub(CORALSCAPES, monkeypatch, tmp_path / "hub")
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)

    _run(CORALSCAPES, tmp_path / "stage", taxonomy_sha)

    staged = open_staged(tmp_path / "stage", CORALSCAPES, taxonomy_sha)
    assert {revision for _, _, revision in hub.downloaded} == {coralscapes_v2.SOURCE.revision}
    assert list(staged.parts) == ["test", "train"]
    assert {p.ingest.kind for p in staged.parts.values()} == {"dense"}
    assert set(_rows(staged.parts["train"])) == {"a1"}
    a = _rows(staged.parts["train"])["a1"]
    assert (_images_root(staged.stage) / "train" / "a1.jpg").read_bytes() == IMG_A
    assert (_images_root(staged.stage) / "train" / "a1_label.png").read_bytes() == MASK
    assert (a["key"], a["mask_key"], a["group"]) == ("train/a1.jpg", "train/a1_label.png", "train")
    assert a["source_name"] == "a1"
    assert json.loads(a["attrs"]) == {"hf_split": "train", "site": "s1"}
    assert (a["media_type"], a["width"], a["height"]) == ("image/jpeg", 4, 3)
    assert a["etag"] == hashlib.md5(IMG_A).hexdigest()  # noqa: S324
    assert (a["size"], a["crc64nvme"]) == (len(IMG_A), crc64nvme(IMG_A))
    assert a["mask_etag"] == hashlib.md5(MASK).hexdigest()  # noqa: S324
    assert (a["mask_size"], a["mask_crc64nvme"]) == (len(MASK), crc64nvme(MASK))
    assert a["source_fingerprint"] == hashlib.sha256(IMG_A).hexdigest()
    b = _rows(staged.parts["test"])["b1"]
    assert set(_rows(staged.parts["test"])) == {"b1"}
    assert (b["group"], b["media_type"]) == ("test", "image/png")


def test_each_parts_uploads_list_only_its_image_and_mask(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _stage(CORALSCAPES, s3, repo, tmp_path, monkeypatch)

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


def test_instance_ids_are_not_staged(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _stage(CORALSCAPES, s3, repo, tmp_path, monkeypatch)

    assert _staged_images(staged.stage) == [
        "test/b1.png",
        "test/b1_label.png",
        "train/a1.jpg",
        "train/a1_label.png",
    ]


@pytest.mark.parametrize(
    ("dataset", "source"),
    [(CORALSCAPES, coralscapes_v2.SOURCE), (UCSD, ucsd_mosaics.SOURCE)],
)
def test_each_part_records_the_pinned_hf_source_and_the_image_store(
    dataset: str,
    source: DenseSource,
    s3: FakeS3,
    repo: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    staged = _stage(dataset, s3, repo, tmp_path, monkeypatch)

    for part in staged.parts.values():
        recorded = part.ingest.source
        assert recorded.uri == f"hf://datasets/{source.repo}"
        assert (recorded.revision, recorded.license, recorded.citation) == (
            source.revision,
            source.license,
            source.citation,
        )
        assert part.ingest.image_store.prefix == f"images/{dataset}/"


def test_registry_pins_the_taxonomy_and_records_the_curated_label_mapping(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    staged = _stage(CORALSCAPES, s3, repo, tmp_path, monkeypatch)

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
    assert mapping.sha256 == hashlib.sha256(CORALSCAPES_CSV.encode()).hexdigest()
    assert mapping.path is not None
    assert mapping.path.endswith("curated/coralscapes_v2.csv")
    assert mapping.git_ref == CLEAN_GIT.sha
    assert staged.registry.labels.num_rows == 4


def test_reingesting_the_published_revision_stages_nothing(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _stage(CORALSCAPES, s3, repo, tmp_path, monkeypatch)
    publish_pool(s3, first.stage)
    again = tmp_path / "again" / "stage"

    _run(CORALSCAPES, again, first.taxonomy_sha)

    assert [p for p in again.rglob("*") if p.is_file()] == []


def test_reingesting_changed_image_bytes_stages_them_at_a_crc_suffixed_key_only(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _stage(CORALSCAPES, s3, repo, tmp_path, monkeypatch)
    publish_pool(s3, first.stage)
    changed = _red_jpeg(4, 3)
    _hub(CORALSCAPES, monkeypatch, tmp_path / "hub2", with_train(["a1"], [changed], [MASK]))
    again = tmp_path / "again" / "stage"

    _run(CORALSCAPES, again, first.taxonomy_sha)

    part = _train_part(again)
    suffixed = f"train/a1~{crc8(changed)}.jpg"
    assert (_rows(part)["a1"]["key"], _rows(part)["a1"]["mask_key"]) == (
        suffixed,
        "train/a1_label.png",
    )
    assert [u["dst_key"] for u in part.uploads] == [f"images/{CORALSCAPES}/{suffixed}"]
    assert _staged_images(again) == [suffixed]
    assert (_images_root(again) / suffixed).read_bytes() == changed


def test_reingesting_changed_mask_bytes_stages_them_at_a_crc_suffixed_mask_key_only(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _stage(CORALSCAPES, s3, repo, tmp_path, monkeypatch)
    publish_pool(s3, first.stage)
    changed = mask_png([2] * 12, 4, 3)
    _hub(CORALSCAPES, monkeypatch, tmp_path / "hub2", with_train(["a1"], [IMG_A], [changed]))
    again = tmp_path / "again" / "stage"

    _run(CORALSCAPES, again, first.taxonomy_sha)

    part = _train_part(again)
    suffixed = f"train/a1~{crc8(changed)}_label.png"
    assert (_rows(part)["a1"]["key"], _rows(part)["a1"]["mask_key"]) == ("train/a1.jpg", suffixed)
    assert [u["dst_key"] for u in part.uploads] == [f"images/{CORALSCAPES}/{suffixed}"]
    assert _staged_images(again) == [suffixed]
    assert (_images_root(again) / suffixed).read_bytes() == changed


def test_a_stored_image_the_pool_lacks_is_headed_and_not_staged(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stored = f"images/{CORALSCAPES}/train/a1.jpg"
    s3.put(DATASET_BUCKET, stored, IMG_A)
    _hub(CORALSCAPES, monkeypatch, tmp_path / "hub")
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "stage"
    s3.calls.clear()

    _run(CORALSCAPES, stage, taxonomy_sha)

    assert [key for _, _, key, _ in s3.ops("head") if key.startswith("images/")] == [stored]
    train = open_staged(stage, CORALSCAPES, taxonomy_sha).parts["train"]
    assert _rows(train)["a1"]["key"] == "train/a1.jpg"
    assert [u["dst_key"] for u in train.uploads] == [f"images/{CORALSCAPES}/train/a1_label.png"]
    assert "train/a1.jpg" not in _staged_images(stage)


def test_a_dropped_row_stages_nothing_and_is_counted_in_its_part(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shards = with_train(["a1", "gifimg"], [IMG_A, GIF], [MASK, MASK])

    staged = _stage(CORALSCAPES, s3, repo, tmp_path, monkeypatch, shards)

    assert set(_rows(staged.parts["train"])) == {"a1"}
    assert not [name for name in _staged_images(staged.stage) if "gifimg" in name]
    assert staged.parts["train"].ingest.stats.dropped["image_unreadable_header"] == 1
    assert staged.parts["test"].ingest.stats.dropped["image_unreadable_header"] == 0


def test_a_split_whose_rows_are_all_dropped_fails_the_run_after_the_others_are_staged(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hub(CORALSCAPES, monkeypatch, tmp_path / "hub", with_train(["g1"], [GIF], [MASK]))
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "stage"

    with pytest.raises(EmptiedGroups, match=r"train.*'image_unreadable_header': 1"):
        _run(CORALSCAPES, stage, taxonomy_sha)

    staged = open_staged(stage, CORALSCAPES, taxonomy_sha)
    assert list(staged.parts) == ["test"]
    assert set(_rows(staged.parts["test"])) == {"b1"}


def test_staging_refuses_shard_bytes_that_differ_from_the_planned_crc(tmp_path: Path) -> None:
    shard = write_shard(tmp_path / "train.parquet", coralscapes_shard(["a1"], [IMG_A], [MASK]))
    key = f"images/{CORALSCAPES}/train/a1.jpg"
    planned = StagedFile(key, len(IMG_A), crc64nvme(b"other bytes"), "image/jpeg")
    data = HfStagingPlan(
        plan=cast(StagingPlan, None),  # never reached: the CRC check fails first
        shards=HfShards(coralscapes_v2.SOURCE, [(str(shard), "train")], {}),
        ids={("train", "a1"): "a1"},
        objects={"a1": [ShardObject("image", planned)]},
    )
    stage = tmp_path / "stage"

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        HfStagedIngestDataset(stage_dir=str(stage)).save(data)

    assert isinstance(unwrapped(caught.value), SourceChanged)
    assert "train/a1.jpg" in str(unwrapped(caught.value))
    assert not stage.exists()


@pytest.mark.parametrize("dataset", sorted(FIXTURES))
def test_each_shared_load_runs_once_per_run(
    dataset: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hub(dataset, monkeypatch, tmp_path / "hub")
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    loaded: list[str] = []
    for cls in (HfShardsDataset, CuratedLabelMapDataset, PoolFamilyStateDataset):
        original = cls.load

        def counting(
            self: Any, original: Callable[..., Any] = original, name: str = cls.__name__
        ) -> Any:
            loaded.append(name)
            return original(self)

        monkeypatch.setattr(cls, "load", counting)

    _run(dataset, tmp_path / "stage", taxonomy_sha)

    assert sorted(loaded) == [
        "CuratedLabelMapDataset",
        "HfShardsDataset",
        "PoolFamilyStateDataset",
    ]


@pytest.mark.parametrize("dataset", sorted(FIXTURES))
def test_an_unpublishable_tree_is_refused_before_any_hugging_face_or_s3_call(
    dataset: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = _hub(dataset, monkeypatch, tmp_path / "hub")
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    s3.calls.clear()
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: DIRTY_GIT)

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        _run(dataset, tmp_path / "stage", taxonomy_sha)

    assert isinstance(unwrapped(caught.value), PublishRefused)
    assert (hub.listed, hub.downloaded) == ([], [])
    assert s3.calls == []


@pytest.mark.parametrize("dataset", sorted(FIXTURES))
def test_an_unpublished_taxonomy_pin_is_refused_before_any_hugging_face_call(
    dataset: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = _hub(dataset, monkeypatch, tmp_path / "hub")
    publish_fixture_taxonomy(s3, repo)

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        _run(dataset, tmp_path / "stage", "0" * 64)

    assert isinstance(unwrapped(caught.value), PublishRefused)
    assert (hub.listed, hub.downloaded) == ([], [])


def _local_shards(tmp_path: Path, shards: dict[str, dict[str, pa.Array]]) -> HfShards:
    """Coralscapes shards written locally, each ``<split>`` file read as that split."""
    local = [
        (str(write_shard(tmp_path / f"{split}.parquet", cols)), split)
        for split, cols in shards.items()
    ]
    vocab = {int(k): v for k, v in ID2LABEL.items()}
    return HfShards(coralscapes_v2.SOURCE, local, vocab)


def test_read_rows_keeps_readable_rows_and_counts_each_drop_in_its_group(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The vocabulary ids are 1, 2, 7 and 9, so 8 is outside it.
    shards = _local_shards(
        tmp_path,
        {
            "train": coralscapes_shard(
                ["a1", "gifimg", "badmask"],
                [IMG_A, GIF, IMG_A],
                [MASK, MASK, mask_png([0, 8] * 6, 4, 3)],
            ),
            "validation": coralscapes_shard(["v1"], [IMG_B], [MASK_B]),
            "test": coralscapes_shard(["g1"], [GIF], [MASK]),
        },
    )
    ids = {("train", "a1"): "a1", ("train", "gifimg"): "gifimg", ("train", "badmask"): "badmask"}
    ids |= {("validation", "v1"): "v1", ("test", "g1"): "g1"}
    labels = pa.table({"label_id": pa.array([1, 2, 7, 9], pa.int32())})

    with caplog.at_level("WARNING"):
        rows, label_counts, dropped = read_rows(shards, ids, labels)

    assert [r["image_id"] for r in rows] == ["a1", "v1"]
    assert label_counts.to_pylist() == [
        {"image_id": "a1", "label_id": 2, "n": 4},
        {"image_id": "a1", "label_id": 7, "n": 3},
        {"image_id": "v1", "label_id": 1, "n": 6},
    ]
    assert dropped == {
        "test": {"image_unreadable_header": 1, "mask_invalid": 0},
        "train": {"image_unreadable_header": 1, "mask_invalid": 1},
        "validation": NO_DROPS,
    }
    assert "gifimg" in caplog.text
    assert "badmask" in caplog.text
