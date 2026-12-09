"""``kedro run --pipelines=coralnet_pool_ingest``: a part per changed CoralNet source, and the labels."""

from __future__ import annotations

import json
import re
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pyarrow.parquet as pq
import pytest
from coralnet.test_ingest import (  # noqa: F401
    COMPLETED,
    JPEG,
    PREFIX,
    SRC,
    RecordingS3,
    _crc8,
    _fixture_build,
    _key,
    _mark_failed,
    source,
)
from kedro_run import run_pipeline, unwrapped
from s3_fake import FakeS3, crc64nvme, md5_hex
from seed_fixtures import publish_pool

from segdata_etl.datasets.coralnet import ingest
from segdata_etl.pipelines.coralnet_pool_ingest import nodes
from segdata_etl.pipelines.external_pool_ingest.nodes import EmptiedGroups
from segdata_etl.pool.stage import family_snapshot
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import PublishRefused
from segdata_spec.git import GitState, Publishable
from segdata_spec.pool import IngestPart, LabelRegistry

GIT = GitState(sha="abcdef1234567", dirty=False, pushed=True)


def _put_build(source: FakeS3, run: str, build: ingest.BuildTables | None = None) -> None:  # noqa: F811
    build = build or _fixture_build()
    base = f"etl-outputs/coralnet/{run}/coralnet_"
    for kind, frame in (("annotations", build.annotations), ("images", build.images)):
        source.put(SRC, f"{base}{kind}_{run}.parquet", frame.to_parquet(index=False))
    source.put(SRC, f"{base}id2name_{run}.json", b'{"100": "Acropora", "200": "Sand"}')


@pytest.fixture
def staging(
    source: RecordingS3,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> RecordingS3:
    """Point every catalog dataset at ``source`` with a clean, pushed repo holding ``uv.lock``."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_text("lock")
    monkeypatch.setenv("MERMAID_CORALNET_BUCKET", SRC)
    monkeypatch.delenv("MERMAID_CORALNET_PREFIX", raising=False)
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: source)
    monkeypatch.setattr("segdata_spec.git.find_repo_root", lambda _start: repo)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: GIT)
    _put_build(source, "run1")
    return source


def _ingest(tmp_path: Path, source_ids: str = "all") -> None:
    """Run ``coralnet_pool_ingest`` on build run ``run1`` into ``tmp_path``'s stage dir and cache."""
    params = {
        "build_run": "run1",
        "source_ids": source_ids,
        "stage_dir": str(tmp_path / "stage"),
        "cache_dir": str(tmp_path / "cache"),
        "workers": 1,
    }
    run_pipeline("coralnet_pool_ingest", params)


def _refusal(error_type: type[BaseException], pattern: str, tmp_path: Path) -> None:
    """Run ``coralnet_pool_ingest``; assert it raised ``error_type`` with ``pattern`` in its text."""
    with pytest.raises(Exception) as caught:
        _ingest(tmp_path)
    error = unwrapped(caught.value)
    assert isinstance(error, error_type)
    assert re.search(pattern, str(error)), str(error)


def _group_dirs(tmp_path: Path, group: str) -> list[Path]:
    root = tmp_path / "stage" / DATASET_BUCKET / "pool" / "coralnet" / group
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []


def _only_part(tmp_path: Path, group: str) -> Path:
    (part_dir,) = _group_dirs(tmp_path, group)
    return part_dir


def _part_json(part_dir: Path) -> IngestPart:
    return IngestPart.model_validate_json((part_dir / "ingest.json").read_bytes())


@pytest.mark.parametrize("build_run", [None, 20261207], ids=["null", "int"])
def test_check_inputs_refuses_a_build_run_that_is_not_a_string(build_run: Any) -> None:
    with pytest.raises(ValueError, match="needs `build_run`"):
        nodes.check_inputs(cast(Publishable, None), build_run, "all", 1)


def test_a_new_source_stages_one_part_with_its_copies_and_writes_nothing_to_s3(
    staging: RecordingS3, tmp_path: Path
) -> None:
    before = dict(staging.objects)

    _ingest(tmp_path)

    s1 = _only_part(tmp_path, "s1")
    assert pq.read_table(s1 / "images.parquet").column("image_id").to_pylist() == ["10"]
    assert pq.read_table(s1 / "points.parquet").num_rows == 3
    part = _part_json(s1)
    assert (part.source.type, part.source.uri, part.source.revision) == (
        "coralnet-scrape",
        f"s3://{SRC}/{PREFIX}/",
        COMPLETED[1],
    )
    copies = [json.loads(line) for line in (s1 / "copies.jsonl").read_text().splitlines()]
    assert copies == [
        {
            "src_bucket": SRC,
            "src_key": _key(1, "10"),
            "src_etag": md5_hex(JPEG),
            "dst_bucket": DATASET_BUCKET,
            "dst_key": "images/coralnet/s1/10.jpg",
            "etag": md5_hex(JPEG),
            "size": len(JPEG),
            "crc64nvme": crc64nvme(JPEG),
        }
    ]
    s2_copies = (_only_part(tmp_path, "s2") / "copies.jsonl").read_text().splitlines()
    assert [json.loads(line)["dst_key"] for line in s2_copies] == ["images/coralnet/s2/20.png"]
    assert staging.copy_calls == [] and staging.puts == []
    assert staging.objects == before


def test_a_run_loads_the_family_snapshot_once(
    staging: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[str] = []

    def counted(*args: Any) -> Any:
        loads.append(args[-1])
        return family_snapshot(*args)

    monkeypatch.setattr("segdata_etl.io_nodes.family_snapshot", counted)

    _ingest(tmp_path)

    assert loads == ["coralnet"]


def test_the_label_registry_holds_the_builds_labels(staging: RecordingS3, tmp_path: Path) -> None:
    _ingest(tmp_path)

    (registry_dir,) = _group_dirs(tmp_path, "_labels")
    LabelRegistry.model_validate_json((registry_dir / "ingest.json").read_bytes())
    labels = pq.read_table(registry_dir / "labels.parquet").to_pylist()
    assert [(row["label_id"], row["name"]) for row in labels] == [(100, "Acropora"), (200, "Sand")]


def test_an_unchanged_source_stages_no_new_part(staging: RecordingS3, tmp_path: Path) -> None:
    _ingest(tmp_path)
    publish_pool(staging, tmp_path / "stage")
    first = {group: _group_dirs(tmp_path, group) for group in ("s1", "s2", "_labels")}

    _ingest(tmp_path)

    assert {group: _group_dirs(tmp_path, group) for group in first} == first


def test_a_rerun_rewrites_the_copy_plan_of_a_staged_part(
    staging: RecordingS3, tmp_path: Path
) -> None:
    _ingest(tmp_path)
    copies = _only_part(tmp_path, "s1") / "copies.jsonl"
    written = copies.read_text()
    copies.unlink()

    _ingest(tmp_path)

    assert copies.read_text() == written


def test_a_rerun_before_publish_reuses_the_staged_parts_with_no_head(
    staging: RecordingS3, tmp_path: Path
) -> None:
    _ingest(tmp_path)
    shutil.rmtree(tmp_path / "stage" / "checkpoints")
    staging.heads.clear()

    _ingest(tmp_path)

    assert staging.image_heads() == []


class _Clock:
    """Sets the day the stage writers read as now."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.day = datetime(2026, 12, 1, 9, tzinfo=UTC)
        clock = self

        class _Now(datetime):
            @classmethod
            def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
                return clock.day

        monkeypatch.setattr("segdata_spec.stage.datetime", _Now)
        monkeypatch.setattr("segdata_etl.pool.stage.datetime", _Now)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    return _Clock(monkeypatch)


def _ingest_and_publish(staging: RecordingS3, tmp_path: Path, build: ingest.BuildTables) -> None:
    _put_build(staging, "run1", build)
    _ingest(tmp_path)
    publish_pool(staging, tmp_path / "stage")


def test_changed_original_bytes_stage_a_new_part_with_a_crc_suffixed_copy(
    staging: RecordingS3, tmp_path: Path, clock: _Clock
) -> None:
    _ingest_and_publish(staging, tmp_path, _fixture_build())
    changed = JPEG[:-3] + bytes([JPEG[-3] ^ 0xFF]) + JPEG[-2:]
    staging.put(SRC, _key(1, "10"), changed)
    clock.day = datetime(2026, 12, 2, 9, tzinfo=UTC)

    _ingest(tmp_path)

    _, second = sorted(_group_dirs(tmp_path, "s1"), key=lambda d: _part_json(d).created_at)
    copies = [json.loads(line) for line in (second / "copies.jsonl").read_text().splitlines()]
    assert [entry["dst_key"] for entry in copies] == [f"images/coralnet/s1/10~{_crc8(changed)}.jpg"]


def test_an_original_deleted_after_publish_stages_no_new_part_and_no_head(
    staging: RecordingS3, tmp_path: Path, clock: _Clock
) -> None:
    _ingest_and_publish(staging, tmp_path, _fixture_build())
    del staging.objects[(SRC, _key(1, "10"))]
    staging.heads.clear()
    clock.day = datetime(2026, 12, 2, 9, tzinfo=UTC)

    _ingest(tmp_path)

    assert len(_group_dirs(tmp_path, "s1")) == 1
    assert staging.image_heads() == []


def test_an_image_only_an_older_part_holds_is_reused_from_that_part(
    staging: RecordingS3, tmp_path: Path, clock: _Clock
) -> None:
    _ingest_and_publish(staging, tmp_path, _fixture_build(annotate_12=True))
    clock.day = datetime(2026, 12, 2, 9, tzinfo=UTC)
    _ingest_and_publish(staging, tmp_path, _fixture_build())
    del staging.objects[(SRC, _key(1, "12"))]
    clock.day = datetime(2026, 12, 3, 9, tzinfo=UTC)

    _put_build(staging, "run1", _mark_failed(_fixture_build(annotate_12=True), "12", "not_found"))

    _ingest(tmp_path)

    newest = max(_group_dirs(tmp_path, "s1"), key=lambda d: _part_json(d).created_at)
    rows = pq.read_table(newest / "images.parquet").to_pylist()
    assert [(row["image_id"], row["key"], row["width"]) for row in rows] == [
        ("10", "s1/10.jpg", 3000),
        ("12", "s1/12.jpg", 10),
    ]
    assert _part_json(newest).stats.dropped["no_dimensions"] == 0


def test_a_source_left_with_no_point_stages_no_part_and_is_refused_as_emptied(
    staging: RecordingS3, tmp_path: Path, clock: _Clock
) -> None:
    _ingest_and_publish(staging, tmp_path, _fixture_build())
    clock.day = datetime(2026, 12, 2, 9, tzinfo=UTC)
    build = _fixture_build()
    build.annotations.loc[build.annotations["image_id"] == "20", "row"] = 480

    _put_build(staging, "run1", build)

    _refusal(EmptiedGroups, "'s2'", tmp_path)

    assert len(_group_dirs(tmp_path, "s2")) == 1
    assert len(_group_dirs(tmp_path, "s1")) == 1


def test_an_image_in_neither_the_scrape_nor_the_pool_is_dropped_as_source_missing(
    staging: RecordingS3, tmp_path: Path
) -> None:
    _put_build(staging, "run1", _fixture_build(annotate_12=True))
    del staging.objects[(SRC, _key(1, "12"))]

    _ingest(tmp_path)

    part = _part_json(_only_part(tmp_path, "s1"))
    assert part.stats.dropped["source_missing"] == 1
    assert part.stats.n_images == 1


def test_an_image_the_marker_lists_as_skipped_is_dropped_as_skipped_by_scraper(
    staging: RecordingS3, tmp_path: Path
) -> None:
    marker = {"completed_at": COMPLETED[2], "skipped_image_ids": [21]}
    staging.put(SRC, f"{PREFIX}/s2/_complete.json", json.dumps(marker).encode())

    _ingest(tmp_path)

    dropped = _part_json(_only_part(tmp_path, "s2")).stats.dropped
    assert (dropped["skipped_by_scraper"], dropped["no_dimensions"]) == (1, 0)


def test_a_source_whose_images_are_all_dropped_stages_no_part_and_is_refused_as_emptied(
    staging: RecordingS3, tmp_path: Path
) -> None:
    del staging.objects[(SRC, _key(2, "20"))]

    _refusal(EmptiedGroups, "'s2'", tmp_path)

    assert _group_dirs(tmp_path, "s2") == []
    assert len(_group_dirs(tmp_path, "s1")) == 1
    assert len(_group_dirs(tmp_path, "_labels")) == 1


def test_a_run_that_stops_on_its_second_source_has_staged_the_registry(
    staging: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = ingest._ingest_source

    def stop_on_s2(client: Any, build: ingest.BuildTables, source_id: int, **kwargs: Any) -> Any:
        if source_id == 2:
            raise RuntimeError("stopped")
        return real(client, build, source_id, **kwargs)

    monkeypatch.setattr(ingest, "_ingest_source", stop_on_s2)

    _refusal(RuntimeError, "stopped", tmp_path)

    assert len(_group_dirs(tmp_path, "s1")) == 1
    assert len(_group_dirs(tmp_path, "_labels")) == 1


def test_the_recorded_command_is_the_kedro_run_line(staging: RecordingS3, tmp_path: Path) -> None:
    _ingest(tmp_path, source_ids="1;2")

    assert _part_json(_only_part(tmp_path, "s1")).etl.command == (
        "kedro run --pipelines=coralnet_pool_ingest "
        f"'--params=build_run=run1,source_ids=1;2,stage_dir={tmp_path / 'stage'}'"
    )


def test_source_ids_narrow_the_ingest_to_those_sources(
    staging: RecordingS3, tmp_path: Path
) -> None:
    _ingest(tmp_path, source_ids="2")

    assert (_group_dirs(tmp_path, "s1"), len(_group_dirs(tmp_path, "s2"))) == ([], 1)


def test_a_rerun_reads_its_checkpoint_under_the_stage_dir(
    staging: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ingest, "_CHECKPOINT_BATCH", 1)
    monkeypatch.setattr(ingest, "_CHECKPOINT_EVERY", 1)
    _put_build(staging, "run1", _fixture_build(annotate_12=True))
    staging.fail_on_head = 2
    with pytest.raises(Exception, match="interrupted"):
        _ingest(tmp_path)
    staging.fail_on_head = None
    staging.heads.clear()

    _ingest(tmp_path)

    run = tmp_path / "stage" / "checkpoints" / "coralnet-run1-abcdef1"
    assert sorted(path.name for path in run.iterdir()) == ["s1.parquet", "s2.parquet"]
    assert staging.image_heads() == [_key(1, "12"), _key(2, "20")]


def test_a_source_without_a_completion_time_is_refused_before_any_probe(
    staging: RecordingS3, tmp_path: Path
) -> None:
    del staging.objects[(SRC, f"{PREFIX}/s2/_complete.json")]

    _refusal(RuntimeError, "s2", tmp_path)

    assert staging.image_heads() == []


def test_an_unpublishable_tree_is_refused_before_any_s3_call(
    staging: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dirty = GitState(sha="abcdef1234567", dirty=True, pushed=True)
    monkeypatch.setattr("segdata_spec.git.probe_git", lambda _dir: dirty)

    _refusal(PublishRefused, "uncommitted changes", tmp_path)

    assert staging.calls == []


def test_a_missing_bucket_env_var_refuses_before_any_s3_call(
    staging: RecordingS3, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MERMAID_CORALNET_BUCKET")

    _refusal(ValueError, "MERMAID_CORALNET_BUCKET", tmp_path)

    assert staging.calls == []
