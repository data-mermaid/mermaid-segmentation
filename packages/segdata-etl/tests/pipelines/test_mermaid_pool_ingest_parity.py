"""``kedro run --pipelines=mermaid_pool_ingest`` stages what ``segdata pool ingest mermaid`` stages.

Both run on one ``FakeS3``; the staged trees must match file for file, the recorded command and
the wall-clock stamp aside.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets.conftest import crc8, jpeg, make_repo, png
from datasets.test_mermaid import (
    BRANCHING,
    CUTOFF,
    ENCRUSTING,
    MASSIVE,
    MERMAID_TAXONOMY,
    RUBBLE,
    SRC_BUCKET,
    ann,
    seed,
    source_image_gets,
)
from kedro_run import run_pipeline
from pool.test_seed import publish_pool
from s3_fake import FakeS3
from taxonomy_fixtures import CLEAN_GIT, TAXONOMY_VERSION

from segdata_etl import cli
from segdata_etl.pipelines.external_pool_ingest.nodes import EmptiedGroups
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import Publishable
from segdata_spec.manifest import SourceInfo
from segdata_spec.schema import TaxonomyTables
from segdata_spec.stage import stage_taxonomy

# An older taxonomy in which growth form g9, ``Branching`` in ``MERMAID_TAXONOMY``, is ``Staghorn``.
OLD_TAXONOMY_VERSION = "20261001-7654321"
OLD_TAXONOMY = TaxonomyTables(
    benthic_attributes=MERMAID_TAXONOMY.benthic_attributes,
    growth_forms=pa.table(
        {"id": ["g2", "g3", "g5", "g9"], "name": ["Encrusting", "Massive", "Massive", "Staghorn"]}
    ),
)
STAGHORN = ("bbb", "Hard coral", "g9", "Staghorn")


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return make_repo(tmp_path, monkeypatch)


@pytest.fixture
def s3(monkeypatch: pytest.MonkeyPatch) -> FakeS3:
    client = FakeS3()
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: client)
    return client


def _publish_taxonomy(s3: FakeS3, base: Path, version: str, tables: TaxonomyTables) -> str:
    """Stage ``tables`` as ``mermaid-benthic`` at ``version``, copy it into ``s3``; return its sha256."""
    stage_dir = base / f"taxonomy-{version}"
    _, sha = stage_taxonomy(
        stage_dir,
        bucket=DATASET_BUCKET,
        name="mermaid-benthic",
        version=version,
        tables=tables,
        etl_package="segdata-etl",
        etl_command="segdata taxonomy",
        source=SourceInfo(type="mermaid-api", uri="https://api.test", revision="r1"),
        repo=Publishable(git=CLEAN_GIT, uv_lock_sha256="0" * 64),
    )
    root = stage_dir / DATASET_BUCKET
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        s3.put(DATASET_BUCKET, path.relative_to(root).as_posix(), path.read_bytes())
    return sha


def _segdata(s3: FakeS3, stage: Path, pin: tuple[str, str]) -> int:
    argv = ["pool", "ingest", "mermaid", "--stage-dir", str(stage)]
    argv += ["--cache-dir", str(stage.parent / "cache"), "--annotation-date-cutoff", CUTOFF]
    argv += ["--taxonomy-version", pin[0], "--taxonomy-manifest-sha256", pin[1]]
    args = cli.build_parser().parse_args([*argv, "--workers", "2"])
    return int(args.run(args, s3))


def _kedro(stage: Path, pin: tuple[str, str]) -> None:
    params = {
        "stage_dir": str(stage),
        "cache_dir": str(stage.parent / "cache"),
        "taxonomy_version": pin[0],
        "taxonomy_manifest_sha256": pin[1],
        "annotation_date_cutoff": CUTOFF,
        "workers": 2,
    }
    run_pipeline("mermaid_pool_ingest", params)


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


def _copies(tree: dict[str, bytes | dict[str, Any]]) -> list[tuple[str, str]]:
    """The source and destination key of every planned copy of ``tree``, in path order."""
    blobs = [v for k, v in tree.items() if k.endswith("copies.jsonl")]
    rows = [
        json.loads(line) for blob in blobs if isinstance(blob, bytes) for line in blob.splitlines()
    ]
    return [(row["src_key"], row["dst_key"]) for row in rows]


def _first_ingest(s3: FakeS3, tmp_path: Path, pin: tuple[str, str]) -> None:
    """Stage a first ingest with ``segdata`` and publish its pool."""
    first = tmp_path / "first" / "stage"
    assert _segdata(s3, first, pin) == 0
    publish_pool(s3, first)


@pytest.fixture
def pin(s3: FakeS3, repo: Path) -> tuple[str, str]:
    return TAXONOMY_VERSION, _publish_taxonomy(s3, repo.parent, TAXONOMY_VERSION, MERMAID_TAXONOMY)


def test_a_first_ingest_stages_the_same_tree(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    rows = [
        ann("i1", "p1", 10, 20, ENCRUSTING),
        ann("i1", "p2", 30, 40, RUBBLE),
        ann("i2", "p3", 1, 2, MASSIVE, region=("r2", "Pacific")),
        ann("i3", "p4", 7, 8, BRANCHING),
        ann("j1", "p5", 1, 1),
        ann("gone", "p6", 2, 2),
        ann("bad", "p7", 3, 3),
        ann("late", "p8", 4, 4, updated_on=datetime(2026, 9, 1, tzinfo=UTC)),
    ]
    images = {"i1": png(8, 6), "i2": jpeg(12, 9), "i3": png(5, 5), "bad": b"GIF89a-unreadable"}
    seed(s3, rows, images)
    s3.put(SRC_BUCKET, "mermaid/j1.jpg", jpeg(10, 8))

    assert _segdata(s3, tmp_path / "old" / "stage", pin) == 0
    _kedro(tmp_path / "new" / "stage", pin)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert len(_copies(old)) == 4
    assert new == old


def test_a_reingest_of_unchanged_sources_reuses_the_part_with_no_image_read(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    seed(s3, [ann("a", "p1", 1, 1), ann("b", "p2", 2, 2)], {"a": png(4, 4), "b": png(6, 6)})
    _first_ingest(s3, tmp_path, pin)

    assert _segdata(s3, tmp_path / "old" / "stage", pin) == 0
    s3.calls.clear()
    _kedro(tmp_path / "new" / "stage", pin)

    assert _tree(tmp_path / "new" / "stage") == _tree(tmp_path / "old" / "stage") == {}
    assert source_image_gets(s3) == []


def test_replaced_source_bytes_get_the_same_crc_suffixed_key_and_only_copy(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    seed(s3, [ann("a", "p1", 1, 1), ann("b", "p2", 2, 2)], {"a": png(4, 4), "b": png(6, 6)})
    _first_ingest(s3, tmp_path, pin)
    replaced = png(7, 7)
    s3.put(SRC_BUCKET, "mermaid/b.png", replaced)

    assert _segdata(s3, tmp_path / "old" / "stage", pin) == 0
    _kedro(tmp_path / "new" / "stage", pin)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert new == old
    assert _copies(new) == [("mermaid/b.png", f"images/mermaid/b~{crc8(replaced)}.png")]


def test_a_registry_pinning_another_taxonomy_resolves_its_renamed_growth_form_the_same_way(
    s3: FakeS3, pin: tuple[str, str], repo: Path, tmp_path: Path
) -> None:
    old_pin = (
        OLD_TAXONOMY_VERSION,
        _publish_taxonomy(s3, repo.parent, OLD_TAXONOMY_VERSION, OLD_TAXONOMY),
    )
    seed(s3, [ann("a", "p1", 1, 1, STAGHORN), ann("a", "p2", 2, 2)], {"a": png(4, 4)})
    _first_ingest(s3, tmp_path, old_pin)
    rows = [ann("a", "p1", 1, 1, BRANCHING), ann("a", "p2", 2, 2), ann("a", "p3", 3, 3, MASSIVE)]
    seed(s3, rows, {"a": png(4, 4)})

    assert _segdata(s3, tmp_path / "old" / "stage", pin) == 0
    _kedro(tmp_path / "new" / "stage", pin)

    old, new = _tree(tmp_path / "old" / "stage"), _tree(tmp_path / "new" / "stage")
    assert new == old
    (labels,) = (tmp_path / "new" / "stage").rglob("_labels/*/labels.parquet")
    names = {row["label_id"]: row["name"] for row in pq.read_table(labels).to_pylist()}
    assert names == {1: "Rubble::", 2: "Hard coral::Branching", 3: "Hard coral::Massive"}


def test_every_image_dropped_fails_after_staging_the_same_tree(
    s3: FakeS3, pin: tuple[str, str], tmp_path: Path
) -> None:
    seed(s3, [ann("gone", "p1", 1, 1)], {})
    stage = tmp_path / "new" / "stage"

    assert _segdata(s3, tmp_path / "old" / "stage", pin) == 1
    with pytest.raises(EmptiedGroups, match="image_deleted_at_source"):
        _kedro(stage, pin)

    assert _tree(stage) == _tree(tmp_path / "old" / "stage")
