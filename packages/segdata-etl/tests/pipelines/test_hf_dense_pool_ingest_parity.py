"""``kedro run --pipelines=<dataset>_pool_ingest`` stages what ``segdata pool ingest <dataset>`` stages.

Both run on one ``FakeS3`` and one faked Hugging Face hub; the staged trees must match file for
file, the recorded command and the wall-clock stamp aside.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from datasets import test_coralscapes_v2 as coralscapes
from datasets import test_ucsd_mosaics as ucsd
from datasets.conftest import crc8, ingest_args, make_repo, publish_fixture_taxonomy
from datasets.hf_helpers import FakeHub, image_col, install_hub, write_shard
from kedro_run import run_pipeline, unwrapped
from PIL import Image
from pool.test_seed import publish_pool
from s3_fake import FakeS3, crc64nvme
from taxonomy_fixtures import TAXONOMY_VERSION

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
from segdata_etl.datasets import coralscapes_v2
from segdata_etl.pipelines.external_pool_ingest.nodes import EmptiedGroups
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState

DIRTY_GIT = GitState(sha="abc1234", dirty=True, pushed=True)


@dataclass(frozen=True)
class HfFixture:
    """A dense dataset's fixture hub, and the first row whose image a reingest changes.

    ``shards`` builds the shards with the first row's image replaced, or the defaults for None.
    """

    vocabulary: tuple[str, Any]
    curated_csv: tuple[str, str]
    shards: Callable[[bytes | None], dict[str, dict[str, Any]]]
    first_key: str
    first_size: tuple[int, int]


def _coralscapes_shards(image: bytes | None) -> dict[str, dict[str, Any]]:
    if image is None:
        return coralscapes.default_shards()
    return coralscapes.with_train(["a1"], [image], [coralscapes.MASK])


def _ucsd_shards(image: bytes | None) -> dict[str, dict[str, Any]]:
    fr3 = ucsd.shard("FR3", ["a.jpg", "b.jpg"])
    return {
        "data/fr3-00000-of-00001.parquet": {
            **fr3,
            "image": image_col([ucsd.IMG if image is None else image, ucsd.IMG]),
        },
        "data/fr5-00000-of-00001.parquet": ucsd.shard("FR5", ["c.jpg"]),
    }


FIXTURES = {
    coralscapes.DATASET: HfFixture(
        vocabulary=("id2label.json", coralscapes.ID2LABEL),
        curated_csv=(coralscapes.DATASET, coralscapes.CSV),
        shards=_coralscapes_shards,
        first_key="train/a1.jpg",
        first_size=(4, 3),
    ),
    ucsd.DATASET: HfFixture(
        vocabulary=("classes.json", ucsd.CLASSES),
        curated_csv=(ucsd.DATASET, ucsd.CSV),
        shards=_ucsd_shards,
        first_key="fr3/a.jpg",
        first_size=(2, 2),
    ),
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
    shards: dict[str, dict[str, Any]] | None = None,
) -> FakeHub:
    fixture = FIXTURES[dataset]
    return install_hub(
        monkeypatch,
        hub_dir,
        vocabulary=fixture.vocabulary,
        curated_csv=fixture.curated_csv,
        shards=fixture.shards(None) if shards is None else shards,
    )


def _red_jpeg(width: int, height: int) -> bytes:
    """A JPEG of the fixture size whose bytes differ from the fixture's."""
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (200, 10, 10)).save(buf, format="JPEG")
    return buf.getvalue()


def _segdata(dataset: str, s3: FakeS3, stage: Path, taxonomy_sha: str) -> int:
    args = ingest_args(dataset, stage, taxonomy_sha)
    status: int = args.run(args, s3)
    return status


def _kedro(dataset: str, stage: Path, taxonomy_sha: str) -> None:
    params = {
        "stage_dir": str(stage),
        "cache_dir": str(stage.parent / "cache"),
        "taxonomy_version": TAXONOMY_VERSION,
        "taxonomy_manifest_sha256": taxonomy_sha,
        "workers": 2,
    }
    run_pipeline(f"{dataset}_pool_ingest", params)


def _normalised(path: Path) -> bytes | dict[str, Any]:
    """A file's bytes; an ``ingest.json`` parsed, less the command and the wall-clock stamp."""
    if path.name != "ingest.json":
        return path.read_bytes()
    record: dict[str, Any] = json.loads(path.read_bytes())
    del record["etl"]["command"]
    del record["created_at"]
    return record


def _tree(stage: Path) -> dict[str, bytes | dict[str, Any]]:
    return {
        path.relative_to(stage).as_posix(): _normalised(path)
        for path in sorted(stage.rglob("*"))
        if path.is_file()
    }


def _uploads(tree: dict[str, bytes | dict[str, Any]]) -> list[str]:
    """The destination key of every staged upload plan row of ``tree``, in path order."""
    blobs = [v for k, v in tree.items() if k.endswith("uploads.jsonl")]
    return [
        json.loads(line)["dst_key"]
        for blob in blobs
        if isinstance(blob, bytes)
        for line in blob.splitlines()
    ]


@pytest.mark.parametrize("dataset", sorted(FIXTURES))
def test_kedro_stages_the_same_tree_as_segdata(
    dataset: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _hub(dataset, monkeypatch, tmp_path / "hub")
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)

    assert _segdata(dataset, s3, tmp_path / "old" / "stage", taxonomy_sha) == 0
    _kedro(dataset, tmp_path / "new" / "stage", taxonomy_sha)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert any(k.endswith("uploads.jsonl") for k in old)
    assert any(k.startswith(f"{DATASET_BUCKET}/images/{dataset}/") for k in old)
    assert new == old


@pytest.mark.parametrize("dataset", sorted(FIXTURES))
def test_kedro_keys_changed_bytes_of_a_published_image_as_segdata_does(
    dataset: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = FIXTURES[dataset]
    _hub(dataset, monkeypatch, tmp_path / "hub")
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    first = tmp_path / "first" / "stage"
    assert _segdata(dataset, s3, first, taxonomy_sha) == 0
    publish_pool(s3, first)
    changed = _red_jpeg(*fixture.first_size)
    _hub(dataset, monkeypatch, tmp_path / "hub2", fixture.shards(changed))

    assert _segdata(dataset, s3, tmp_path / "old" / "stage", taxonomy_sha) == 0
    _kedro(dataset, tmp_path / "new" / "stage", taxonomy_sha)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert new == old
    stem = fixture.first_key.removesuffix(".jpg")
    assert _uploads(new) == [f"images/{dataset}/{stem}~{crc8(changed)}.jpg"]


def test_kedro_fails_after_staging_when_a_split_loses_every_image(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = coralscapes.DATASET
    shards = coralscapes.with_train(["g1"], [coralscapes.GIF], [coralscapes.MASK])
    _hub(dataset, monkeypatch, tmp_path / "hub", shards)
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    stage = tmp_path / "new" / "stage"

    assert _segdata(dataset, s3, tmp_path / "old" / "stage", taxonomy_sha) == 1
    with pytest.raises(EmptiedGroups, match="train"):
        _kedro(dataset, stage, taxonomy_sha)

    assert _tree(stage) == _tree(tmp_path / "old" / "stage")


def test_kedro_heads_a_stored_image_the_pool_lacks_as_segdata_does(
    s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = coralscapes.DATASET
    stored = f"images/{dataset}/train/a1.jpg"
    s3.put(DATASET_BUCKET, stored, coralscapes.IMG_A)
    _hub(dataset, monkeypatch, tmp_path / "hub")
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)

    assert _segdata(dataset, s3, tmp_path / "old" / "stage", taxonomy_sha) == 0
    s3.calls.clear()
    _kedro(dataset, tmp_path / "new" / "stage", taxonomy_sha)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert new == old
    assert [key for _, _, key, _ in s3.ops("head") if key.startswith("images/")] == [stored]
    assert stored not in _uploads(new)
    assert f"images/{dataset}/train/a1_label.png" in _uploads(new)


def test_staging_refuses_shard_bytes_that_differ_from_the_planned_crc(tmp_path: Path) -> None:
    shard = write_shard(
        tmp_path / "train.parquet",
        coralscapes.shard(["a1"], [coralscapes.IMG_A], [coralscapes.MASK]),
    )
    key = f"images/{coralscapes.DATASET}/train/a1.jpg"
    planned = StagedFile(key, len(coralscapes.IMG_A), crc64nvme(b"other bytes"), "image/jpeg")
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

    _kedro(dataset, tmp_path / "stage", taxonomy_sha)

    assert sorted(loaded) == [
        "CuratedLabelMapDataset",
        "HfShardsDataset",
        "PoolFamilyStateDataset",
    ]


@pytest.mark.parametrize("dataset", sorted(FIXTURES))
def test_kedro_refuses_an_unpublishable_tree_before_any_hugging_face_or_s3_call(
    dataset: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = _hub(dataset, monkeypatch, tmp_path / "hub")
    taxonomy_sha = publish_fixture_taxonomy(s3, repo)
    s3.calls.clear()
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: DIRTY_GIT)

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        _kedro(dataset, tmp_path / "stage", taxonomy_sha)

    assert isinstance(unwrapped(caught.value), PublishRefused)
    assert (hub.listed, hub.downloaded) == ([], [])
    assert s3.calls == []


@pytest.mark.parametrize("dataset", sorted(FIXTURES))
def test_kedro_refuses_an_unpublished_taxonomy_pin_before_any_hugging_face_call(
    dataset: str, s3: FakeS3, repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = _hub(dataset, monkeypatch, tmp_path / "hub")
    publish_fixture_taxonomy(s3, repo)

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        _kedro(dataset, tmp_path / "stage", "0" * 64)

    assert isinstance(unwrapped(caught.value), PublishRefused)
    assert (hub.listed, hub.downloaded) == ([], [])
