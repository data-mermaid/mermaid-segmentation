"""``segdata`` argument parsing and dispatch."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pytest
from s3_fake import FakeS3

from segdata_etl import cli
from segdata_etl.datasets import catlin_seaview


def test_build_catlin_seaview_dispatches_to_its_build_with_the_parsed_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeS3()
    monkeypatch.setattr(cli, "make_s3_client", lambda **_kw: fake)
    calls: list[tuple[argparse.Namespace, Any]] = []

    def build(args: argparse.Namespace, client: Any) -> int:
        calls.append((args, client))
        return 7

    monkeypatch.setattr(catlin_seaview, "build", build)
    argv = ["build", "catlin_seaview", "--stage-dir", str(tmp_path)]
    argv += ["--taxonomy-version", "20261101-1234567", "--taxonomy-manifest-sha256", "a" * 64, "-v"]

    assert cli.main(argv) == 7

    ((args, client),) = calls
    assert client is fake
    assert (args.stage_dir, args.taxonomy_version, args.taxonomy_manifest_sha256) == (
        tmp_path,
        "20261101-1234567",
        "a" * 64,
    )
    assert (args.workers, args.verbose) == (16, True)
