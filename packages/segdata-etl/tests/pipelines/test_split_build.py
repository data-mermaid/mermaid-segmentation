"""``kedro run --pipelines=split_build``: the CoralNet split built from pinned versions and input files."""

from __future__ import annotations

import functools
import hashlib
import inspect
from pathlib import Path
from typing import Any

import pyarrow as pa
import pytest
import yaml
from kedro_run import run_pipeline, unwrapped
from omegaconf import OmegaConf
from s3_fake import FakeS3
from splits.conftest import FixtureCache
from splits.test_builder import SOURCES, publish_versions, write_inputs
from taxonomy_fixtures import TAXONOMY_VERSION, publish_fixture_taxonomy

from segdata_etl.catalog_datasets import (
    PinnedTables,
    PinnedTaxonomy,
    PinnedTaxonomyDataset,
    PinnedVersionTablesDataset,
)
from segdata_etl.pipelines.split_build import nodes
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import DirtyTree, PublishRefused
from segdata_spec.git import GitState
from segdata_spec.schema import TaxonomyTables
from segdata_spec.splits import check_coverage

# Small enough to anneal in a test, and loose enough that every group may go to val or test.
FAST = {"iters": 300, "restarts": 2, "max_group_frac": 10, "min_class_points": 1}
TAXONOMY = TaxonomyTables(
    benthic_attributes=pa.table(
        {
            "id": ["1", "2", "3"],
            "name": ["Hard coral", "Acropora", "Sand"],
            "parent_id": [None, "1", None],
        }
    ),
    growth_forms=pa.table({"id": ["9"], "name": ["Branching"]}),
)


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    client = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda: client)
    return client


@pytest.fixture(autouse=True)
def _clean_tree(monkeypatch: pytest.MonkeyPatch) -> None:
    """The build records the sha of a clean tree; the test checkout may be dirty."""
    monkeypatch.setattr(
        "segdata_etl.catalog_datasets.clean_git_state",
        lambda _start: GitState("abc1234", False, True),
    )


@pytest.fixture
def cache(tmp_path: Path) -> FixtureCache:
    return FixtureCache(cache_dir=tmp_path / "cache", repo_dir=tmp_path / "repo")


def _params(
    s3: FakeS3, cache: FixtureCache, tmp_path: Path, split_params: dict[str, Any]
) -> dict[str, Any]:
    curated, raw = publish_versions(cache)
    taxonomy_sha = publish_fixture_taxonomy(s3, cache.repo_dir, TAXONOMY)
    return {
        "coralnet_version": curated.version,
        "coralnet_manifest_sha256": curated.manifest_sha256,
        "raw_version": raw.version,
        "raw_manifest_sha256": raw.manifest_sha256,
        "taxonomy_version": TAXONOMY_VERSION,
        "taxonomy_manifest_sha256": taxonomy_sha,
        "cache_dir": str(cache.cache_dir),
        "out_dir": str(tmp_path / "out"),
        **{name: str(path) for name, path in write_inputs(tmp_path).items()},
        "split_params": split_params,
    }


@pytest.fixture
def built(s3: FakeS3, cache: FixtureCache, tmp_path: Path) -> tuple[Path, dict[str, Any]]:
    params = _params(s3, cache, tmp_path, FAST)
    run_pipeline("split_build", params)
    return tmp_path / "out", params


def _meta(out_dir: Path) -> dict[str, Any]:
    meta: dict[str, Any] = yaml.safe_load((out_dir / "coralnet.meta.yaml").read_text())
    return meta


def test_split_file_covers_every_group_of_the_curated_version(built):
    check_coverage(built[0] / "coralnet.csv", "coralnet", {f"s{s}" for s in SOURCES})


def test_meta_records_the_given_pins(built):
    out_dir, params = built
    assert _meta(out_dir)["pins"] == {
        "coralnet": {
            "version": params["coralnet_version"],
            "manifest_sha256": params["coralnet_manifest_sha256"],
        },
        "coralnet-raw": {
            "version": params["raw_version"],
            "manifest_sha256": params["raw_manifest_sha256"],
        },
        "mermaid-benthic": {
            "version": params["taxonomy_version"],
            "manifest_sha256": params["taxonomy_manifest_sha256"],
        },
    }


def test_meta_records_each_input_sha256(built):
    out_dir, params = built
    names = ["near_dup_labels", "metadata", "test_sources", "exclude_sources", "training_config"]
    expected = {name: hashlib.sha256(Path(params[name]).read_bytes()).hexdigest() for name in names}
    recorded = {name: entry["sha256"] for name, entry in _meta(out_dir)["inputs"].items()}
    assert recorded == expected


def test_meta_records_the_excluded_sources_the_bucket_and_the_git_sha(built):
    meta = _meta(built[0])
    assert meta["excluded_sources"] == [99]
    assert meta["bucket"] == DATASET_BUCKET
    assert meta["git"] == {"sha": "abc1234"}


def test_a_dotted_split_params_override_reaches_the_meta(s3, cache, tmp_path):
    # ``kedro run --params`` nests a dotted key the same way.
    override = OmegaConf.to_container(OmegaConf.from_dotlist(["split_params.w_size=2.0"]))
    assert isinstance(override, dict)
    params = _params(s3, cache, tmp_path, {**FAST, **override["split_params"]})

    run_pipeline("split_build", params)

    assert _meta(tmp_path / "out")["parameters"]["w_size"] == 2.0


def test_a_dirty_tree_stops_the_run_before_the_build_node(s3, cache, tmp_path, monkeypatch):
    def refuse(_start: Path) -> GitState:
        raise DirtyTree("dirty")

    def build_ran(**_kwargs: Any) -> None:
        raise AssertionError("the build node ran on a dirty tree")

    monkeypatch.setattr("segdata_etl.catalog_datasets.clean_git_state", refuse)
    monkeypatch.setattr("segdata_etl.pipelines.split_build.nodes.build_split", build_ran)
    params = _params(s3, cache, tmp_path, FAST)

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        run_pipeline("split_build", params)

    assert isinstance(unwrapped(caught.value), DirtyTree)
    assert not (tmp_path / "out").exists()


def test_an_unpublished_taxonomy_stops_the_build_before_any_put(s3, cache, tmp_path, monkeypatch):
    params = _params(s3, cache, tmp_path, FAST)
    empty = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda: empty)

    with pytest.raises(Exception) as caught:  # noqa: PT011 - Kedro wraps the dataset error
        run_pipeline("split_build", params)

    assert isinstance(unwrapped(caught.value), PublishRefused)
    assert "not published" in str(unwrapped(caught.value))
    assert empty.ops("put") == []
    assert not (tmp_path / "out").exists()


def _record_argument(
    monkeypatch: pytest.MonkeyPatch, node_name: str, arg: str, seen: list[object]
) -> None:
    """Wrap node ``node_name`` so each call records the object passed as ``arg``."""
    func = getattr(nodes, node_name)

    @functools.wraps(func)
    def recording(*args: Any, **kwargs: Any) -> Any:
        seen.append(inspect.signature(func).bind(*args, **kwargs).arguments[arg])
        return func(*args, **kwargs)

    monkeypatch.setattr(nodes, node_name, recording)


def test_each_shared_load_runs_once_per_run(s3, cache, tmp_path, monkeypatch):
    loaded: list[str] = []
    coralnet_loaded: list[object] = []
    consumers: list[object] = []
    tables_load = PinnedVersionTablesDataset.load
    taxonomy_load = PinnedTaxonomyDataset.load

    def count_tables(self: PinnedVersionTablesDataset) -> PinnedTables:
        loaded.append(self._pin.name)
        tables = tables_load(self)
        if self._pin.name == "coralnet":
            coralnet_loaded.append(tables)
        return tables

    def count_taxonomy(self: PinnedTaxonomyDataset) -> PinnedTaxonomy:
        loaded.append("taxonomy")
        return taxonomy_load(self)

    monkeypatch.setattr(PinnedVersionTablesDataset, "load", count_tables)
    monkeypatch.setattr(PinnedTaxonomyDataset, "load", count_taxonomy)
    _record_argument(monkeypatch, "check_inputs", "coralnet", consumers)
    _record_argument(monkeypatch, "count_classes", "coralnet", consumers)
    _record_argument(monkeypatch, "split_meta", "coralnet", consumers)

    run_pipeline("split_build", _params(s3, cache, tmp_path, FAST))

    assert sorted(loaded) == ["coralnet", "coralnet-raw", "taxonomy"]
    assert len(consumers) == 3
    assert all(received is coralnet_loaded[0] for received in consumers)
