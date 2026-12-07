from __future__ import annotations

from pathlib import Path

import pytest

from segdata_etl import cli

from .raw_trees import jpg_bytes, write_catlin_tree

CSV = "quadratid,x,y,label_name\n1,1,1,Sand\n"


def _tiny_tree(root: Path) -> Path:
    return write_catlin_tree(root, {"ATL": CSV}, {"ATL/1": jpg_bytes(8)})


@pytest.mark.parametrize(
    ("dataset", "build_tree"),
    [("catlin_seaview", _tiny_tree)],
)
def test_c1_dry_run_exits_zero_and_writes_nothing(
    tmp_path, fake_s3, monkeypatch, dataset, build_tree
):
    monkeypatch.setattr(cli, "make_s3_client", lambda **_kw: fake_s3)
    tree = build_tree(tmp_path / "raw")

    code = cli.main(["ingest", dataset, "--data-dir", str(tree), "--dry-run"])

    assert code == 0
    assert fake_s3.objects == {}
