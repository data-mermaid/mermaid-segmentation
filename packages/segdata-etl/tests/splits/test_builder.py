from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from segdata_etl.pipelines.split_build.nodes import build, check_inputs
from segdata_etl.splits.anneal import anneal
from segdata_etl.splits.builder import SplitParams, _best_assignment, build_split
from segdata_spec.git import GitState
from segdata_spec.manifest import IngestRef, ParentRef, Pin

from .conftest import (
    FixtureCache,
    images_table,
    label_counts_table,
    labels_table,
)

SOURCES = [10, 11, 12, 13, 14, 15, 16, 17, 99]
CURATED_VERSION = "20261120-aaaaaaa"
RAW_VERSION = "20261119-bbbbbbb"


def write_inputs(tmp_path: Path) -> dict[str, Path]:
    """Write the five split input files; return their paths by runtime param."""
    paths = {
        "near_dup_labels": tmp_path / "near_dup_labels.csv",
        "metadata": tmp_path / "metadata.csv",
        "test_sources": tmp_path / "test_sources.txt",
        "exclude_sources": tmp_path / "exclude_sources.txt",
        "training_config": tmp_path / "training.yaml",
    }
    paths["near_dup_labels"].write_text(
        "image_a,image_b,label,source_a,source_b\ni12a,i13a,fp,12,13\n"
    )
    paths["metadata"].write_text(
        "source_id,admins,latitude,longitude\n"
        + "".join(f"{s},admin{s},{s}.0,0.0\n" for s in SOURCES)
    )
    paths["test_sources"].write_text("10  # whole component goes to test\n")
    paths["exclude_sources"].write_text("99\n")
    paths["training_config"].write_text("training:\n  class_subset: [Hard coral, Sand]\n")
    return paths


def publish_versions(
    cache: FixtureCache,
    *,
    raw_extra: list[tuple[str, str, str | None, int]] = (),
    declare_parent: bool = True,
    curated_ingests: tuple[IngestRef, ...] = (),
    raw_ingests: tuple[IngestRef, ...] = (),
) -> tuple[Pin, Pin]:
    """Stage the curated ``coralnet`` and the ``coralnet-raw`` versions; return their pins."""
    curated_rows = [(f"i{s}{c}", f"s{s}", f"C{s}{c}=", 100) for s in SOURCES for c in "ab"]
    counts = [(image_id, 1 + 2 * (i % 2), 10) for i, (image_id, *_) in enumerate(curated_rows)]
    # In the raw parent, s10 and s11 hold a byte-identical image.
    raw_rows = [
        *curated_rows,
        ("r10", "s10", "SHARED=", 7),
        ("r11", "s11", "SHARED=", 7),
        *raw_extra,
    ]
    raw = cache.dataset(
        "coralnet-raw", RAW_VERSION, images=images_table(raw_rows), ingests=raw_ingests
    )
    parents = (
        (
            ParentRef(
                dataset="coralnet-raw", version=raw.version, manifest_sha256=raw.manifest_sha256
            ),
        )
        if declare_parent and not curated_ingests
        else ()
    )
    curated = cache.dataset(
        "coralnet",
        CURATED_VERSION,
        images=images_table(curated_rows),
        labels=labels_table([(1, "Acropora"), (3, "Sand")]),
        label_counts=label_counts_table(counts),
        parents=parents,
        ingests=curated_ingests,
    )
    return curated, raw


# check_inputs: the raw version must be the curated version's, and universe images need a CRC.


def _check(cache: FixtureCache, curated: Pin, raw: Pin) -> list[int]:
    sources, *_ = check_inputs(
        cache.tables(curated),
        cache.tables(raw),
        {99},
        GitState("abc1234", False, True),
        {},
    )
    return sources


def test_null_crc_in_a_universe_source_stops_the_build(fixture_cache):
    curated, raw = publish_versions(
        fixture_cache, raw_extra=[("r12", "s12", None, 7), ("r14", "s14", None, 7)]
    )
    with pytest.raises(ValueError, match=r"2 images.*\[12, 14\]"):
        _check(fixture_cache, curated, raw)


def test_null_crc_in_an_excluded_source_does_not_stop_the_build(fixture_cache):
    curated, raw = publish_versions(fixture_cache, raw_extra=[("r99", "s99", None, 7)])
    assert _check(fixture_cache, curated, raw) == [10, 11, 12, 13, 14, 15, 16, 17]


def test_curated_version_without_the_raw_parent_stops_the_build(fixture_cache):
    curated, raw = publish_versions(fixture_cache, declare_parent=False)
    with pytest.raises(ValueError, match="coralnet-raw"):
        _check(fixture_cache, curated, raw)


def test_raw_pin_that_is_not_the_curated_parent_stops_the_build(fixture_cache):
    curated, _ = publish_versions(fixture_cache)
    other_raw = fixture_cache.dataset(
        "coralnet-raw", "20261118-ccccccc", images=images_table([("z1", "s10", "Z=", 1)])
    )
    with pytest.raises(ValueError, match="20261118-ccccccc"):
        _check(fixture_cache, curated, other_raw)


def _ingests(*ids: str) -> tuple[IngestRef, ...]:
    return tuple(
        IngestRef(group=f"g{i}", ingest_id=ingest_id, sha256="a" * 64)
        for i, ingest_id in enumerate(ids)
    )


def test_pooled_curated_and_raw_versions_with_identical_ingests_build(fixture_cache):
    ingests = _ingests("20261201-1111111", "20261201-2222222")
    curated, raw = publish_versions(fixture_cache, curated_ingests=ingests, raw_ingests=ingests)
    assert _check(fixture_cache, curated, raw) == [10, 11, 12, 13, 14, 15, 16, 17]


def test_pooled_versions_with_different_ingests_stop_the_build(fixture_cache):
    curated, raw = publish_versions(
        fixture_cache,
        curated_ingests=_ingests("20261201-1111111", "20261201-2222222"),
        raw_ingests=_ingests("20261201-1111111", "20261201-3333333"),
    )
    with pytest.raises(ValueError, match="20261120-aaaaaaa.*20261119-bbbbbbb"):
        _check(fixture_cache, curated, raw)


def test_pooled_curated_version_with_a_v1_raw_version_stops_the_build(fixture_cache):
    curated, raw = publish_versions(fixture_cache, curated_ingests=_ingests("20261201-1111111"))
    with pytest.raises(ValueError, match="schema_version"):
        _check(fixture_cache, curated, raw)


# build: the split of the universe, and an ``excluded`` row per excluded source of the version.


def _build_node(excluded: set[int]) -> pd.DataFrame:
    universe = [10, 11, 12, 13, 14, 15, 16, 17]
    keys = [(s, f"C{s}{c}=", 100) for s in SOURCES for c in "ab"]
    split_table, _, _ = build(
        sources=universe,
        n_images=pd.Series(dict.fromkeys(SOURCES, 2)),
        counts=pd.DataFrame({"hard coral": 10, "sand": 10}, index=universe),
        subset={"hard coral", "sand"},
        raw_keys=pd.DataFrame(
            [*keys, (10, "SHARED=", 7), (11, "SHARED=", 7)],
            columns=["source_id", "crc64nvme", "size"],
        ),
        near_labels=pd.DataFrame(columns=["source_a", "source_b", "label"]),
        metadata=pd.DataFrame(
            [(s, f"admin{s}", float(s), 0.0) for s in SOURCES],
            columns=["source_id", "admins", "latitude", "longitude"],
        ),
        test_sources={10},
        excluded=excluded,
        split_params={"iters": 300, "restarts": 2, "max_group_frac": 10, "min_class_points": 1},
    )
    return split_table


def test_split_table_has_exactly_the_four_columns():
    assert list(_build_node({99}).columns) == ["group", "source_id", "split_group", "split"]


def test_test_source_component_goes_to_test():
    table = _build_node({99}).set_index("source_id")
    assert table.loc[[10, 11], "split"].tolist() == ["test", "test"]


def test_excluded_source_is_listed_with_the_excluded_split_and_no_split_group():
    row = _build_node({99}).set_index("source_id").loc[99]
    assert (row["group"], row["split"]) == ("s99", "excluded")
    assert pd.isna(row["split_group"])


def test_exclude_source_outside_the_version_writes_no_row():
    assert 555 not in _build_node({99, 555})["source_id"].tolist()


# build_split: eligibility and grouping, with no published versions.


def _build(
    n_images: dict[int, int],
    *,
    counts: dict[int, dict[str, int]],
    keys: list[tuple[int, str, int]] = (),
    near: list[tuple[int, int]] = (),
    metadata: list[tuple[int, str, float, float]] = (),
    test_sources: set[int] = frozenset(),
    **params: float,
) -> pd.DataFrame:
    sources = sorted(n_images)
    split_table, _, _ = build_split(
        sources=sources,
        n_images=pd.Series(n_images),
        counts=pd.DataFrame.from_dict(counts, orient="index").fillna(0),
        image_keys=pd.DataFrame(keys, columns=["source_id", "crc64nvme", "size"]),
        near_labels=pd.DataFrame(
            [(a, b, "dup") for a, b in near], columns=["source_a", "source_b", "label"]
        ),
        metadata=pd.DataFrame(metadata, columns=["source_id", "admins", "latitude", "longitude"]),
        test_sources=set(test_sources),
        subset={"common", "rare"},
        params=SplitParams(
            **{
                "max_group_frac": 10,
                "max_id_gap": 0,
                "iters": 3000,
                "restarts": 2,
                "min_class_points": 1,
                **params,
            }
        ),
    )
    return split_table.set_index("source_id")


def _equal_counts(sources: list[int]) -> dict[int, dict[str, int]]:
    return {s: {"common": 10} for s in sources}


# Thirteen sources of 7 images cannot tile an eval target of about 10 images, so a group of
# exactly 10 images is the best fit for val or test whenever it is eligible.
SMALL = dict.fromkeys(range(3, 16), 7)


def test_group_sharing_a_raw_image_stays_in_train_even_when_it_would_fit_an_eval_split():
    n_images = {1: 5, 2: 5, **SMALL}
    table = _build(
        n_images,
        counts=_equal_counts(list(n_images)),
        keys=[(1, "SHARED=", 7), (2, "SHARED=", 7)],
    )
    assert table.loc[[1, 2], "split"].tolist() == ["train", "train"]


def test_group_above_the_cap_stays_in_train_even_when_it_would_fit_an_eval_split():
    # The cap is 0.75 * 10.1 = 7.6 images: source 1 (10 images) is over it, the 7-image sources not.
    n_images = {1: 10, **SMALL}
    table = _build(n_images, counts=_equal_counts(list(n_images)), max_group_frac=0.75)
    assert table.loc[1, "split"] == "train"
    assert set(table["split"]) == {"train", "val", "test"}


@pytest.mark.parametrize(
    ("near", "metadata"),
    [
        ([(2, 6)], []),
        ([], [(2, "a", np.nan, np.nan), (6, "a", np.nan, np.nan)]),
    ],
    ids=["near-duplicate link", "project link"],
)
def test_sources_linked_only_by_a_near_duplicate_or_a_project_share_a_split_group(near, metadata):
    n_images = dict.fromkeys(range(1, 11), 10)
    table = _build(
        n_images,
        counts=_equal_counts(list(n_images)),
        near=near,
        metadata=metadata,
        max_id_gap=4,
    )
    assert table.loc[2, "split_group"] == table.loc[6, "split_group"]
    assert table["split_group"].nunique() == 9


def test_build_split_without_a_movable_group_names_the_likely_causes():
    n_images = {1: 10, 2: 10, 3: 10}
    with pytest.raises(ValueError, match="test_sources"):
        _build(n_images, counts=_equal_counts(list(n_images)), test_sources={1, 2, 3})


def test_best_assignment_returns_the_restart_with_the_lowest_cost():
    groups = 12
    X = np.full((groups, 1), 10.0)
    n = np.full(groups, 10.0)
    grp = pd.DataFrame({"eligible": [True] * groups, "fixed": [-1] * groups})
    targets = (12.0, 12.0)
    params = SplitParams(iters=5, restarts=4, w_size=10.0, seed=2)

    def one(seed: int) -> tuple[np.ndarray, float]:
        return anneal(
            X,
            n,
            X.sum(0),
            grp["eligible"].to_numpy(),
            targets,
            (0.1, 0.1),
            params.w_size,
            np.array([True]),
            np.array([0.0]),
            params.w_coverage,
            params.iters,
            seed,
            grp["fixed"].to_numpy(),
        )

    runs = [one(params.seed + r) for r in range(params.restarts)]
    costs = [c for _, c in runs]
    assert costs[0] > min(costs)  # the minimum is on a later restart, so keeping the first fails
    assignment, cost = _best_assignment(
        X, n, grp, targets, (0.1, 0.1), np.array([True]), np.array([0.0]), params
    )
    assert cost == min(costs)
    assert assignment.tolist() == runs[costs.index(min(costs))][0].tolist()
