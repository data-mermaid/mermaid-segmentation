"""Tests for ``segdata_etl.pool.selection``: the selection config, its record and its resolved refs."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import pydantic
import pytest
import yaml
from s3_fake import FakeS3

from pool.test_seed import labels_of, publish_pool, staged_ref
from pool.test_stage import FAMILY, REPO, SOURCE, labels_table, stage_spec_part
from segdata_etl.pool.selection import (
    SelectionConfig,
    parse_selection,
    resolve_labels_ingest,
    resolve_selection,
    selection_record,
)
from segdata_spec import DATASET_BUCKET
from segdata_spec.errors import ManifestNotFound, PublishRefused
from segdata_spec.git import probe_git
from segdata_spec.stage import stage_registry


def config(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "dataset": "coralnet-raw",
        "family": FAMILY,
        "kind": "points",
        "policy": "pinned",
        "pinned": {},
        "labels_ingest": "20261206-aaaaaaa",
        "taxonomy": None,
        "label_mode": "identity",
        "source": {"type": "coralnet-scrape", "citation": None, "license": None},
    }
    return {**base, **overrides}


def part_dir(stage: Path, group: str, ingest_id: str) -> Path:
    return stage / DATASET_BUCKET / "pool" / FAMILY / group / ingest_id


def test_pinned_policy_resolves_exactly_the_pinned_refs(tmp_path):
    stage = tmp_path / "stage"
    s1 = stage_spec_part(stage, "s1", ["a"])
    s2 = stage_spec_part(stage, "s2", ["b"])
    stage_spec_part(stage, "s3", ["c"])
    fake = FakeS3()
    publish_pool(fake, stage)
    cfg = SelectionConfig.model_validate(config(pinned={"s2": s2.ingest_id, "s1": s1.ingest_id}))

    assert resolve_selection(cfg, fake) == [
        staged_ref(stage, "s1", part_dir(stage, "s1", s1.ingest_id)),
        staged_ref(stage, "s2", part_dir(stage, "s2", s2.ingest_id)),
    ]


def test_pinned_group_absent_from_the_pool_is_not_found(tmp_path):
    stage = tmp_path / "stage"
    s1 = stage_spec_part(stage, "s1", ["a"])
    fake = FakeS3()
    publish_pool(fake, stage)
    cfg = SelectionConfig.model_validate(
        config(pinned={"s1": s1.ingest_id, "s9": "20261206-0000000"})
    )

    with pytest.raises(ManifestNotFound, match="s9/20261206-0000000"):
        resolve_selection(cfg, fake)


def test_latest_policy_resolves_the_newest_part_of_each_group(tmp_path):
    stage = tmp_path / "stage"
    stage_spec_part(stage, "s1", ["a"])
    newer = stage_spec_part(stage, "s1", ["a", "b"])
    s2 = stage_spec_part(stage, "s2", ["c"])
    fake = FakeS3()
    publish_pool(fake, stage)
    cfg = SelectionConfig.model_validate(config(policy="latest", labels_ingest=None))

    assert resolve_selection(cfg, fake) == [
        staged_ref(stage, "s1", part_dir(stage, "s1", newer.ingest_id)),
        staged_ref(stage, "s2", part_dir(stage, "s2", s2.ingest_id)),
    ]


def test_latest_policy_without_labels_ingest_takes_the_newest_registry(tmp_path):
    stage = tmp_path / "stage"
    for labels in (labels_table(), labels_of({1: "x", 2: "y"})):
        registry, sha = stage_registry(
            stage,
            bucket=DATASET_BUCKET,
            family=FAMILY,
            labels=labels,
            source=SOURCE,
            etl_package="segdata-etl",
            etl_command="test",
            repo=REPO,
        )
    fake = FakeS3()
    publish_pool(fake, stage)
    cfg = SelectionConfig.model_validate(config(policy="latest", labels_ingest=None))

    assert resolve_labels_ingest(cfg, fake) == (registry.ingest_id, sha)


def test_latest_policy_with_no_published_registry_is_not_found():
    cfg = SelectionConfig.model_validate(config(policy="latest", labels_ingest=None))

    with pytest.raises(ManifestNotFound, match="no published label registry"):
        resolve_labels_ingest(cfg, FakeS3())


def test_latest_policy_with_pinned_ingests_is_refused():
    with pytest.raises(pydantic.ValidationError, match="latest selection cannot pin"):
        SelectionConfig.model_validate(config(policy="latest", pinned={"s1": "20261206-aaaaaaa"}))


def test_unknown_key_in_the_yaml_is_refused():
    data = yaml.safe_dump(config(groups=["s1"])).encode()

    with pytest.raises(pydantic.ValidationError, match="groups"):
        parse_selection(data)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(  # noqa: S603
        ["git", "-c", "commit.gpgsign=false", "-c", "user.name=t", "-c", "user.email=t@e", *args],  # noqa: S607
        cwd=repo,
        check=True,
        capture_output=True,
    )


def _committed_repo(tmp_path: Path, data: bytes) -> tuple[Path, Path]:
    """A git repo holding a committed ``uv.lock`` and selection file with ``data``."""
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "uv.lock").write_bytes(b"lock")
    path = root / "configs" / "sel.yaml"
    path.write_bytes(data)
    _git(root, "init", "-b", "main")
    _git(root, "add", ".")
    _git(root, "commit", "-m", "one")
    return root, path


def test_selection_record_hashes_the_committed_yaml_bytes_at_head(tmp_path):
    first = b"policy: pinned\n"
    second = b"policy: latest\n"
    root, path = _committed_repo(tmp_path, first)
    before = selection_record(root, probe_git(root), path, first, "pinned")
    path.write_bytes(second)
    _git(root, "commit", "-am", "two")
    git = probe_git(root)

    after = selection_record(root, git, path, second, "latest")

    assert before.sha256 == hashlib.sha256(first).hexdigest()
    assert after.sha256 == hashlib.sha256(second).hexdigest()
    assert (after.path, after.git_sha, after.policy) == ("configs/sel.yaml", git.sha, "latest")


@pytest.mark.parametrize("spoil", ["modified", "untracked"])
def test_selection_file_not_committed_at_head_is_refused(tmp_path, spoil):
    root, path = _committed_repo(tmp_path, b"a: 1\n")
    if spoil == "modified":
        path.write_bytes(b"a: 2\n")
    else:
        path = root / "configs" / "new.yaml"
        path.write_bytes(b"a: 2\n")

    with pytest.raises(PublishRefused):
        selection_record(root, probe_git(root), path, path.read_bytes(), "pinned")
