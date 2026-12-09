"""Tests for the ``segdata`` CLI's import cost."""

from __future__ import annotations

import subprocess
import sys


def test_importing_cli_does_not_load_heavy_dependencies():
    """A fresh interpreter importing the CLI loads neither coralnet_scraper nor ibis."""
    code = (
        "import sys, segdata_etl.cli; "
        "print(sorted(m for m in ('coralnet_scraper', 'ibis') if m in sys.modules))"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
