import hashlib
import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pyarrow as pa
import pytest
from spec_helpers import EXTRACTOR, feature_index

from segdata_spec import stage
from segdata_spec.errors import (
    ManifestNotFound,
    ObjectExists,
    PinMismatch,
    PublishRefused,
    SchemaValidationError,
)
from segdata_spec.git import GitState, Publishable
from segdata_spec.layout import cache_path, pool_labels_prefix, pool_part_prefix
from segdata_spec.manifest import (
    ImageStore,
    IngestRef,
    ParentRef,
    Pin,
    RegistryRef,
    Selection,
    SourceInfo,
)
from segdata_spec.pool import (
    IngestPart,
    PartStats,
    SeedInfo,
    content_sha256,
    ingest_id,
    read_registry,
    registry_content_sha256,
)
from segdata_spec.schema import DatasetTables, TaxonomyTables
from segdata_spec.stage import (
    compute_diff,
    read_parent_tables,
    stage_dataset,
    stage_feature_set,
    stage_part,
    stage_registry,
    stage_taxonomy,
)

BUCKET = "seg-bucket"
VERSION = "20261120-abcdef1"
PREFIX = f"datasets/ds/{VERSION}/"
TABLES = (
    "images.parquet",
    "points.parquet",
    "labels.parquet",
    "stats/label_counts.parquet",
)
CLEAN = GitState(sha="abcdef1234567", dirty=False, pushed=True)
LOCK = b"lock-bytes"
CREATED_AT = datetime(2026, 12, 6, 23, 59, 59, tzinfo=UTC)
STORE = ImageStore(bucket="img-bucket", prefix="images/ds/", owner="segdata")
SOURCE = SourceInfo(type="test", uri="s3://src/", revision="r1")


def _images(rows: list[tuple[str, str, int, str]]) -> pa.Table:
    """Rows are (image_id, etag, size, group)."""
    return pa.table(
        {
            "image_id": [r[0] for r in rows],
            "key": [f"images/{r[0]}.jpg" for r in rows],
            "etag": [r[1] for r in rows],
            "size": [r[2] for r in rows],
            "media_type": ["image/jpeg"] * len(rows),
            "width": [4] * len(rows),
            "height": [4] * len(rows),
            "group": [r[3] for r in rows],
            "source_fingerprint": ["fp"] * len(rows),
            "source_name": pa.nulls(len(rows), pa.string()),
            "crc64nvme": pa.nulls(len(rows), pa.string()),
            "mask_key": pa.nulls(len(rows), pa.string()),
            "mask_etag": pa.nulls(len(rows), pa.string()),
            "mask_size": pa.nulls(len(rows), pa.int64()),
            "mask_crc64nvme": pa.nulls(len(rows), pa.string()),
            "attrs": pa.nulls(len(rows), pa.string()),
        }
    )


def _points(rows: list[tuple[str, int, int, int]]) -> pa.Table:
    """Rows are (image_id, row, col, label_id); annotator is fixed."""
    return pa.table(
        {
            "image_id": [r[0] for r in rows],
            "row": [r[1] for r in rows],
            "col": [r[2] for r in rows],
            "label_id": [r[3] for r in rows],
            "annotator": ["default"] * len(rows),
        }
    )


def _dataset_tables(
    images: pa.Table | None = None, points: pa.Table | None = None
) -> DatasetTables:
    return DatasetTables(
        images=images
        if images is not None
        else _images([("a", "e1", 10, "g1"), ("b", "e2", 20, "g1"), ("c", "e3", 30, "g2")]),
        points=points if points is not None else _points([("a", 1, 1, 5), ("b", 2, 2, 6)]),
        labels=pa.table(
            {
                "label_id": [5, 6],
                "name": ["x", "y"],
                "mapping_source": ["curated", "curated"],
                "mermaid_benthic_attribute_id": pa.nulls(2, pa.string()),
                "mermaid_benthic_attribute": pa.nulls(2, pa.string()),
                "mermaid_growth_form": pa.nulls(2, pa.string()),
            }
        ),
        label_counts=pa.table({"image_id": ["a", "b"], "label_id": [5, 6], "n": [1, 1]}),
    )


@pytest.fixture
def repo(tmp_path: Path) -> Publishable:
    return Publishable(git=CLEAN, uv_lock_sha256=hashlib.sha256(LOCK).hexdigest())


@pytest.fixture
def stage_dir(tmp_path: Path) -> Path:
    return tmp_path / "stage"


def _stage(stage_dir: Path, repo: Publishable, **overrides):
    kwargs = {
        "parent_dirs": (stage_dir,),
        "bucket": BUCKET,
        "dataset": "ds",
        "version": VERSION,
        "kind": "points",
        "tables": _dataset_tables(),
        "image_store": STORE,
        "etl_package": "segdata-etl",
        "etl_command": "segdata build ds",
        "source": SOURCE,
        "repo": repo,
    }
    kwargs.update(overrides)
    return stage_dataset(stage_dir, **kwargs)


def _version_dir(stage_dir: Path, prefix: str = PREFIX) -> Path:
    return cache_path(stage_dir, BUCKET, prefix)


def _files(stage_dir: Path) -> list[Path]:
    return sorted(p for p in stage_dir.rglob("*") if p.is_file()) if stage_dir.exists() else []


@pytest.fixture
def write_log(monkeypatch) -> list[Path]:
    """Paths written, in order."""
    written: list[Path] = []
    real = stage._atomic_write

    def spy(path: Path, data: bytes) -> None:
        written.append(path)
        real(path, data)

    monkeypatch.setattr(stage, "_atomic_write", spy)
    return written


def test_tables_precede_manifest(stage_dir, repo, write_log):
    manifest, sha = _stage(stage_dir, repo)

    version_dir = _version_dir(stage_dir)
    assert write_log[-1] == version_dir / "manifest.json"
    assert sorted(p.relative_to(version_dir).as_posix() for p in write_log[:-1]) == sorted(TABLES)
    stored = (version_dir / "manifest.json").read_bytes()
    assert sha == hashlib.sha256(stored).hexdigest()
    images_bytes = (version_dir / "images.parquet").read_bytes()
    entry = manifest.files["images.parquet"]
    assert entry.sha256 == hashlib.sha256(images_bytes).hexdigest()
    assert (entry.bytes, entry.rows) == (len(images_bytes), 3)
    assert manifest.etl.git_sha == "abcdef1234567"
    assert manifest.etl.git_dirty is False
    assert manifest.etl.uv_lock_sha256 == hashlib.sha256(b"lock-bytes").hexdigest()


def test_stats_are_derived_from_tables(stage_dir, repo):
    manifest, _ = _stage(stage_dir, repo, dropped={"missing_image": 4})

    assert manifest.stats.model_dump() == {
        "n_images": 3,
        "n_points": 2,
        "n_groups": 2,
        "image_bytes": 60,
        "dropped": {"missing_image": 4},
    }


def test_existing_different_table_raises_and_manifest_is_not_written(stage_dir, repo):
    version_dir = _version_dir(stage_dir)
    version_dir.mkdir(parents=True)
    (version_dir / "images.parquet").write_bytes(b"old")

    with pytest.raises(ObjectExists):
        _stage(stage_dir, repo)

    assert (version_dir / "images.parquet").read_bytes() == b"old"
    assert not (version_dir / "manifest.json").exists()


def test_diff_counts_image_and_point_changes():
    parent = {
        "images.parquet": _images([("a", "e1", 1, "g"), ("b", "e2", 2, "g"), ("c", "e3", 3, "g")]),
        "points.parquet": _points([("a", 1, 1, 5), ("b", 2, 2, 5)]),
    }
    child = {
        "images.parquet": _images([("b", "e2", 2, "g"), ("c", "e9", 3, "g"), ("d", "e4", 4, "g")]),
        "points.parquet": _points([("b", 2, 2, 5), ("b", 3, 3, 6), ("d", 1, 1, 5)]),
    }

    diff = compute_diff(parent, child)

    assert diff.model_dump() == {
        "images_added": 1,
        "images_removed": 1,
        "images_changed": 1,
        "points_added": 2,
        "points_removed": 1,
    }


def _parent_version(stage_dir, repo):
    tables = _dataset_tables(
        images=_images([("a", "e1", 10, "g1"), ("b", "e2", 20, "g1")]),
        points=_points([("a", 1, 1, 5), ("b", 2, 2, 6)]),
    )
    _, sha = _stage(stage_dir, repo, dataset="parent", version="20261101-1234567", tables=tables)
    return ParentRef(dataset="parent", version="20261101-1234567", manifest_sha256=sha)


def test_parent_pin_mismatch_writes_nothing(stage_dir, repo):
    parent = _parent_version(stage_dir, repo)
    bad = parent.model_copy(update={"manifest_sha256": "0" * 64})
    before = _files(stage_dir)

    with pytest.raises(PinMismatch):
        _stage(stage_dir, repo, parents=(bad,))

    assert _files(stage_dir) == before


def test_diff_is_taken_against_the_first_parent_only(stage_dir, repo):
    first = _parent_version(stage_dir, repo)
    ghost = ParentRef(dataset="ghost", version="20261001-7654321", manifest_sha256="1" * 64)
    child = _dataset_tables(
        images=_images([("b", "e2", 20, "g1"), ("c", "e3", 30, "g2")]),
        points=_points([("b", 2, 2, 6)]),
    )

    manifest, _ = _stage(stage_dir, repo, parents=(first, ghost), tables=child)

    assert manifest.parents == (first, ghost)
    assert manifest.diff_from_parent.model_dump() == {
        "images_added": 1,
        "images_removed": 1,
        "images_changed": 0,
        "points_added": 0,
        "points_removed": 1,
    }


def _taxonomy_kwargs(repo: Publishable, tables: TaxonomyTables) -> dict:
    return {
        "bucket": BUCKET,
        "name": "mermaid-benthic",
        "version": VERSION,
        "tables": tables,
        "etl_package": "segdata-etl",
        "etl_command": "segdata taxonomy",
        "source": SOURCE,
        "repo": repo,
    }


def _taxonomy_tables() -> TaxonomyTables:
    return TaxonomyTables(
        benthic_attributes=pa.table({"id": ["1"], "name": ["Coral"], "parent_id": [None]}),
        growth_forms=pa.table({"id": ["2"], "name": ["Branching"]}),
    )


def test_taxonomy_tables_precede_manifest(stage_dir, repo, write_log):
    tables = _taxonomy_tables()

    manifest, sha = stage_taxonomy(stage_dir, **_taxonomy_kwargs(repo, tables))

    version_dir = cache_path(stage_dir, BUCKET, f"taxonomy/mermaid-benthic/{VERSION}/")
    assert write_log == [
        version_dir / "benthic_attributes.parquet",
        version_dir / "growth_forms.parquet",
        version_dir / "manifest.json",
    ]
    assert sha == hashlib.sha256((version_dir / "manifest.json").read_bytes()).hexdigest()
    assert manifest.files["growth_forms.parquet"].rows == 1


def test_invalid_table_raises_before_any_write(stage_dir, repo):
    original = _dataset_tables()
    tables = replace(original, labels=original.labels.drop(["name"]))

    with pytest.raises(SchemaValidationError):
        _stage(stage_dir, repo, tables=tables)

    assert _files(stage_dir) == []


def test_a_taxonomy_parent_cycle_raises_before_any_write(stage_dir, repo):
    tables = replace(
        _taxonomy_tables(),
        benthic_attributes=pa.table(
            {"id": ["a", "b"], "name": ["A", "B"], "parent_id": ["b", "a"]}
        ),
    )

    with pytest.raises(SchemaValidationError, match="cycle"):
        stage_taxonomy(stage_dir, **_taxonomy_kwargs(repo, tables))

    assert _files(stage_dir) == []


def test_rerun_after_a_partial_stage_adopts_identical_tables(stage_dir, repo):
    _stage(stage_dir, repo)
    version_dir = _version_dir(stage_dir)
    (version_dir / "manifest.json").unlink()

    _, sha = _stage(stage_dir, repo)

    assert sha == hashlib.sha256((version_dir / "manifest.json").read_bytes()).hexdigest()
    assert len(_files(stage_dir)) == 5


def test_read_parent_tables_uses_the_first_dir_holding_the_manifest(tmp_path, repo):
    first, second = tmp_path / "first", tmp_path / "second"
    parent = _parent_version(second, repo)

    tables = read_parent_tables([first, second], BUCKET, parent)

    assert sorted(tables) == ["images.parquet", "points.parquet"]
    parent_dir = _version_dir(second, "datasets/parent/20261101-1234567/")
    assert tables["images.parquet"] == (parent_dir / "images.parquet").read_bytes()


def test_read_parent_tables_prefers_the_earlier_dir(tmp_path, repo):
    first, second = tmp_path / "first", tmp_path / "second"
    parent = _parent_version(first, repo)
    _parent_version(second, repo)
    parent_dir = _version_dir(second, "datasets/parent/20261101-1234567/")
    (parent_dir / "images.parquet").write_bytes(b"differs")

    assert read_parent_tables([first, second], BUCKET, parent)["images.parquet"] != b"differs"


def test_read_parent_tables_names_a_parent_found_in_no_dir(tmp_path):
    ghost = ParentRef(dataset="ghost", version="20261001-7654321", manifest_sha256="1" * 64)

    with pytest.raises(ManifestNotFound, match="datasets/ghost/20261001-7654321/manifest.json"):
        read_parent_tables([tmp_path / "a", tmp_path / "b"], BUCKET, ghost)


def test_read_parent_tables_refuses_a_manifest_that_misses_its_pin(tmp_path, repo):
    parent = _parent_version(tmp_path, repo)
    bad = parent.model_copy(update={"manifest_sha256": "0" * 64})

    with pytest.raises(PinMismatch):
        read_parent_tables([tmp_path], BUCKET, bad)


def _stage_dataset_for_features(stage_dir: Path, repo: Publishable) -> Pin:
    store = ImageStore(bucket=BUCKET, prefix="images/ds/", owner="segdata")
    _, sha = _stage(stage_dir, repo, image_store=store)
    return Pin(name="ds", version=VERSION, manifest_sha256=sha)


def _stage_features(stage_dir: Path, repo: Publishable, dataset: Pin):
    return stage_feature_set(
        stage_dir,
        dataset_dirs=(stage_dir,),
        bucket=BUCKET,
        dataset=dataset,
        family="effnet",
        index=feature_index(["a", "b"]),
        extractor=EXTRACTOR,
        allow_missing=True,
        etl_package="segdata-etl",
        etl_command="segdata features attach ds",
        repo=repo,
    )


@pytest.mark.parametrize("which", ["dataset", "taxonomy", "feature_set"])
def test_a_dirty_publishable_is_refused_and_nothing_is_written(which, stage_dir, repo):
    dirty = Publishable(
        git=GitState(sha="abcdef1234567", dirty=True, pushed=True),
        uv_lock_sha256=repo.uv_lock_sha256,
    )
    if which == "feature_set":
        dataset = _stage_dataset_for_features(stage_dir, repo)
    before = _files(stage_dir)

    with pytest.raises(PublishRefused, match="uncommitted"):
        if which == "dataset":
            _stage(stage_dir, dirty)
        elif which == "taxonomy":
            stage_taxonomy(stage_dir, **_taxonomy_kwargs(dirty, _taxonomy_tables()))
        else:
            _stage_features(stage_dir, dirty, dataset)

    assert _files(stage_dir) == before
    if which != "feature_set":
        assert before == []


@pytest.mark.parametrize("which", ["dataset", "taxonomy"])
def test_existing_staged_manifest_refuses_and_writes_nothing(which, stage_dir, repo):
    prefix = PREFIX if which == "dataset" else f"taxonomy/mermaid-benthic/{VERSION}/"
    version_dir = _version_dir(stage_dir, prefix)
    version_dir.mkdir(parents=True)
    (version_dir / "manifest.json").write_bytes(b"x")

    with pytest.raises(PublishRefused, match="already staged"):
        if which == "dataset":
            _stage(stage_dir, repo)
        else:
            stage_taxonomy(stage_dir, **_taxonomy_kwargs(repo, _taxonomy_tables()))

    assert sorted(p.name for p in version_dir.iterdir()) == ["manifest.json"]


def test_atomic_write_never_overwrites_and_leaves_no_temp_file(tmp_path):
    path = tmp_path / "out.bin"
    path.write_bytes(b"old")

    with pytest.raises(FileExistsError):
        stage._atomic_write(path, b"new")

    assert path.read_bytes() == b"old"
    assert sorted(tmp_path.iterdir()) == [path]


POOL_FIELDS = {
    "pool": "coralnet",
    "ingests": (IngestRef(group="s1", ingest_id="20261206-abcdef0", sha256="b" * 64),),
    "labels_ingest": RegistryRef(ingest_id="20261206-fedcba9", sha256="e" * 64),
    "selection": Selection(
        path="configs/datasets/coralnet-raw.yaml", git_sha="abc", sha256="d" * 64, policy="latest"
    ),
}


def test_stage_dataset_with_pool_fields_writes_a_v3_manifest(stage_dir, repo):
    manifest, _ = _stage(stage_dir, repo, **POOL_FIELDS)

    stored = json.loads((_version_dir(stage_dir) / "manifest.json").read_bytes())
    assert stored["schema_version"] == 3
    assert stored["ingests"] == [
        {"group": "s1", "ingest_id": "20261206-abcdef0", "sha256": "b" * 64}
    ]
    assert (stored["pool"], stored["labels_ingest"]) == (
        "coralnet",
        {"ingest_id": "20261206-fedcba9", "sha256": "e" * 64},
    )
    assert "parents" not in stored
    assert manifest.selection == POOL_FIELDS["selection"]


def test_stage_dataset_refuses_parents_alongside_pool_fields(stage_dir, repo):
    parent = ParentRef(dataset="parent", version="20261101-1234567", manifest_sha256="1" * 64)

    with pytest.raises(ValueError, match="parents"):
        _stage(stage_dir, repo, parents=(parent,), **POOL_FIELDS)

    assert _files(stage_dir) == []


def _stage_part(stage_dir: Path, repo: Publishable, **overrides):
    kwargs = {
        "bucket": BUCKET,
        "family": "coralnet",
        "group": "s1",
        "kind": "points",
        "part_tables": {
            "images.parquet": _images(
                [("a", "e1", 10, "s1"), ("b", "e2", 20, "s1"), ("c", "e3", 30, "s1")]
            ),
            "points.parquet": _points([("a", 1, 1, 5), ("b", 2, 2, 6)]),
        },
        "image_store": STORE,
        "source": SOURCE,
        "etl_package": "segdata-etl",
        "etl_command": "segdata pool seed",
        "created_at": CREATED_AT,
        "repo": repo,
    }
    kwargs.update(overrides)
    return stage_part(stage_dir, **kwargs)


def _counts(rows: list[tuple[str, int, int]]) -> pa.Table:
    """Rows are (image_id, label_id, n)."""
    return pa.table(
        {
            "image_id": [r[0] for r in rows],
            "label_id": pa.array([r[1] for r in rows], pa.int32()),
            "n": pa.array([r[2] for r in rows], pa.int64()),
        }
    )


def _part_dir(root: Path, ref: IngestRef) -> Path:
    return cache_path(root, BUCKET, pool_part_prefix("coralnet", ref.group, ref.ingest_id))


def test_stage_part_writes_the_tables_then_ingest_json(stage_dir, repo, write_log):
    part, ref = _stage_part(stage_dir, repo, dropped={"missing_image": 2})

    part_dir = _part_dir(stage_dir, ref)
    assert write_log[-1].name == "ingest.json"
    assert sorted(p.name for p in write_log[:-1]) == ["images.parquet", "points.parquet"]
    assert all(p.is_relative_to(stage_dir / ".staging") for p in write_log)
    assert sorted(p.name for p in part_dir.iterdir()) == [
        "images.parquet",
        "ingest.json",
        "points.parquet",
    ]
    ingest = (part_dir / "ingest.json").read_bytes()
    assert ref == IngestRef(
        group="s1", ingest_id=part.ingest_id, sha256=hashlib.sha256(ingest).hexdigest()
    )
    assert IngestPart.model_validate_json(ingest) == part
    images_bytes = (part_dir / "images.parquet").read_bytes()
    assert part.files["images.parquet"].sha256 == hashlib.sha256(images_bytes).hexdigest()
    assert part.content_sha256 == content_sha256(part.files, {"missing_image": 2})
    assert part.ingest_id == ingest_id(part.created_at, part.content_sha256)
    assert part.stats == PartStats(
        n_images=3, n_points=2, image_bytes=60, dropped={"missing_image": 2}
    )


def test_stage_part_stages_a_dense_part_with_its_label_counts(stage_dir, repo):
    part, ref = _stage_part(
        stage_dir,
        repo,
        kind="dense",
        part_tables={
            "images.parquet": _images([("a", "e1", 10, "s1")]),
            "stats/label_counts.parquet": _counts([("a", 5, 3)]),
        },
    )

    assert sorted(part.files) == ["images.parquet", "stats/label_counts.parquet"]
    part_dir = _part_dir(stage_dir, ref)
    assert (part_dir / "stats" / "label_counts.parquet").is_file()
    assert not (part_dir / "points.parquet").exists()


def _partial_part_stage(tmp_path: Path, repo: Publishable, data: bytes | None) -> tuple[Path, Path]:
    """Stage a part in ``first``, then lay its points table, or ``data``, under ``second``."""
    first, second = tmp_path / "first", tmp_path / "second"
    _, ref = _stage_part(first, repo)
    target = _part_dir(second, ref)
    target.mkdir(parents=True)
    points = (_part_dir(first, ref) / "points.parquet").read_bytes()
    (target / "points.parquet").write_bytes(points if data is None else data)
    return second, target


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {
                "part_tables": {
                    "images.parquet": _images([("a", "e1", 10, "s2")]),
                    "stats/label_counts.parquet": _counts([("a", 5, 1)]),
                },
                "kind": "dense",
            },
            r"group values \['s2'\]",
        ),
        (
            {
                "part_tables": {
                    "images.parquet": _images([("a", "e1", 10, "s1")] * 2),
                    "stats/label_counts.parquet": _counts([("a", 5, 1)]),
                },
                "kind": "dense",
            },
            r"image_ids \['a'\] repeat",
        ),
        (
            {
                "part_tables": {
                    "images.parquet": _images([("a", "e1", 10, "s1")]),
                    "points.parquet": _points([("a", 1, 1, 5), ("z", 1, 1, 5)]),
                }
            },
            r"points image_ids \['z'\]",
        ),
        (
            {
                "part_tables": {
                    "images.parquet": _images([("a", "e1", 10, "s1")]),
                    "stats/label_counts.parquet": _counts([("a", 5, 1), ("z", 5, 1)]),
                },
                "kind": "dense",
            },
            r"label_counts image_ids \['z'\] are not images of the part",
        ),
        ({"kind": "dense"}, "tables"),
        (
            {
                "part_tables": {"images.parquet": _images([("a", "e1", 10, "s1")])},
                "kind": "dense",
            },
            "tables",
        ),
        (
            {
                "part_tables": {
                    "images.parquet": _images([("a", "e1", 10, "s1")]),
                    "points.parquet": _points([("a", 1, 1, 5)]),
                    "stats/label_counts.parquet": _counts([("a", 5, 1)]),
                }
            },
            "tables",
        ),
        (
            {"part_tables": {"images.parquet": _images([("a", "e1", 10, "s1")])}},
            "tables",
        ),
    ],
    ids=[
        "other-group",
        "repeated-image",
        "orphan-point",
        "orphan-label-count",
        "dense-with-points",
        "dense-without-counts",
        "points-with-counts",
        "points-without",
    ],
)
def test_stage_part_refuses_a_part_that_disagrees_with_itself(stage_dir, repo, overrides, match):
    with pytest.raises(SchemaValidationError, match=match):
        _stage_part(stage_dir, repo, **overrides)

    assert _files(stage_dir) == []


@pytest.mark.parametrize("which", ["part", "registry"])
def test_a_stage_that_fails_before_ingest_json_leaves_no_ingest_folder(
    which, stage_dir, repo, monkeypatch
):
    real = stage._atomic_write

    def fail_on_ingest(path: Path, data: bytes) -> None:
        if path.name == "ingest.json":
            raise OSError("disk full")
        real(path, data)

    monkeypatch.setattr(stage, "_atomic_write", fail_on_ingest)

    with pytest.raises(OSError, match="disk full"):
        if which == "part":
            _stage_part(stage_dir, repo)
        else:
            _stage_registry(stage_dir, repo)

    assert not cache_path(stage_dir, BUCKET, "pool/").exists()


def test_stage_part_adopts_an_identical_staged_table(tmp_path, repo):
    second, target = _partial_part_stage(tmp_path, repo, None)

    _stage_part(second, repo)

    assert (target / "ingest.json").is_file()


def test_stage_part_refuses_a_staged_table_with_other_bytes(tmp_path, repo):
    second, target = _partial_part_stage(tmp_path, repo, b"other")

    with pytest.raises(ObjectExists):
        _stage_part(second, repo)

    assert not (target / "ingest.json").exists()


def _stage_registry(stage_dir: Path, repo: Publishable, **overrides):
    kwargs = {
        "bucket": BUCKET,
        "family": "coralnet",
        "labels": _dataset_tables().labels,
        "source": SOURCE,
        "etl_package": "segdata-etl",
        "etl_command": "segdata pool seed",
        "created_at": CREATED_AT,
        "repo": repo,
    }
    kwargs.update(overrides)
    return stage_registry(stage_dir, **kwargs)


def test_stage_registry_writes_labels_then_ingest_json_and_reads_back(stage_dir, repo, write_log):
    seed = SeedInfo(
        pin=Pin(name="coralnet-raw", version="20261124-5ab21b3", manifest_sha256="e" * 64),
        dropped={"label_unnamed": 3},
    )

    registry, sha = _stage_registry(stage_dir, repo, seed=seed)

    registry_dir = cache_path(stage_dir, BUCKET, pool_labels_prefix("coralnet", registry.ingest_id))
    assert [p.name for p in write_log] == ["labels.parquet", "ingest.json"]
    assert all(p.is_relative_to(stage_dir / ".staging") for p in write_log)
    assert sha == hashlib.sha256((registry_dir / "ingest.json").read_bytes()).hexdigest()
    read, blobs = read_registry((stage_dir,), BUCKET, "coralnet", registry.ingest_id, sha)
    assert read == registry
    assert read.seed == seed
    assert blobs == {"labels.parquet": (registry_dir / "labels.parquet").read_bytes()}
    content = registry_content_sha256(registry.files, None, seed)
    assert registry.content_sha256 == content
    assert registry.ingest_id == ingest_id(registry.created_at, content)


def test_stage_part_and_registry_take_their_id_and_timestamp_from_created_at(stage_dir, repo):
    late = datetime(2026, 12, 7, 23, 59, 59, tzinfo=UTC)

    part, ref = _stage_part(stage_dir, repo, created_at=late)
    registry, _ = _stage_registry(stage_dir, repo, created_at=late)

    part_json = json.loads((_part_dir(stage_dir, ref) / "ingest.json").read_bytes())
    registry_dir = cache_path(stage_dir, BUCKET, pool_labels_prefix("coralnet", registry.ingest_id))
    registry_json = json.loads((registry_dir / "ingest.json").read_bytes())
    assert part.ingest_id.startswith("20261207-")
    assert registry.ingest_id.startswith("20261207-")
    assert part_json["created_at"] == registry_json["created_at"] == "2026-12-07T23:59:59Z"


def test_stage_registry_records_parts_and_dropped_in_the_registry_and_the_content_hash(
    stage_dir, repo
):
    registry, sha = _stage_registry(
        stage_dir, repo, parts={"s1": "20261206-abcdef0"}, dropped={"corrupt": 2}
    )

    read, _ = read_registry((stage_dir,), BUCKET, "coralnet", registry.ingest_id, sha)
    assert read.parts == {"s1": "20261206-abcdef0"}
    assert read.dropped == {"corrupt": 2}
    assert registry.content_sha256 == registry_content_sha256(
        registry.files, None, None, None, {"s1": "20261206-abcdef0"}, {"corrupt": 2}
    )


def test_stage_registry_records_its_taxonomy_in_the_registry_and_the_content_hash(stage_dir, repo):
    taxonomy = Pin(name="taxonomy", version="20261101-2222222", manifest_sha256="d" * 64)

    registry, sha = _stage_registry(stage_dir, repo, taxonomy=taxonomy)

    read, _ = read_registry((stage_dir,), BUCKET, "coralnet", registry.ingest_id, sha)
    assert read.taxonomy == taxonomy
    assert registry.content_sha256 == registry_content_sha256(registry.files, None, None, taxonomy)


def test_stage_registry_without_a_taxonomy_writes_no_taxonomy_key(stage_dir, repo):
    registry, _ = _stage_registry(stage_dir, repo)

    path = cache_path(stage_dir, BUCKET, pool_labels_prefix("coralnet", registry.ingest_id))
    assert b'"taxonomy"' not in (path / "ingest.json").read_bytes()


@pytest.mark.parametrize(
    "labels",
    [
        pa.table(
            {
                "label_id": [5, 6, 6],
                "name": ["x", "y", "y2"],
                "mapping_source": ["curated"] * 3,
                "mermaid_benthic_attribute_id": pa.nulls(3, pa.string()),
                "mermaid_benthic_attribute": pa.nulls(3, pa.string()),
                "mermaid_growth_form": pa.nulls(3, pa.string()),
            }
        )
    ],
    ids=["repeated-id"],
)
def test_stage_registry_refuses_labels_that_break_the_label_rules(stage_dir, repo, labels):
    with pytest.raises(SchemaValidationError, match="label_id"):
        _stage_registry(stage_dir, repo, labels=labels)

    assert _files(stage_dir) == []
