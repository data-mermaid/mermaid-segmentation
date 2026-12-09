"""Tests for the ``segdata build coralnet`` registration."""

from __future__ import annotations

import subprocess
import sys

import pytest

from segdata_etl import cli


@pytest.mark.parametrize("raw", ["", "3,12"])
def test_source_ids_other_than_all_or_ids_joined_by_semicolons_is_a_usage_error(raw, tmp_path):
    argv = ["build", "coralnet", "--stage-dir", str(tmp_path), "--taxonomy-version", "v"]
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(
            [*argv, "--taxonomy-manifest-sha256", "s", "--source-ids", raw]
        )
    assert exc.value.code == 2


def test_importing_cli_does_not_load_heavy_dependencies():
    """A fresh interpreter importing the CLI loads neither coralnet_scraper nor ibis."""
    code = (
        "import sys, segdata_etl.cli; "
        "print(sorted(m for m in ('coralnet_scraper', 'ibis') if m in sys.modules))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
