"""Run a Kedro pipeline of the segdata-etl project in-process, as ``kedro run`` does.

Imported as ``kedro_run``: pytest's default import mode puts ``tests/`` on ``sys.path``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from kedro.framework.session import KedroSession
from kedro.framework.startup import bootstrap_project
from kedro.io import DatasetError

PROJECT = Path(__file__).resolve().parents[1]


def run_pipeline(name: str, params: dict[str, Any], namespaces: list[str] | None = None) -> None:
    """Run pipeline ``name`` with ``params`` as its ``--params``, telemetry off.

    ``namespaces`` runs only those namespaces' nodes, as ``--namespaces`` does.
    """
    os.environ["KEDRO_DISABLE_TELEMETRY"] = "1"
    bootstrap_project(PROJECT)
    with KedroSession.create(project_path=PROJECT, runtime_params=params) as session:
        session.run(pipeline_names=[name], namespaces=namespaces)


def unwrapped(exc: BaseException) -> BaseException:
    """The error a dataset raised, under the ``DatasetError`` wrappers Kedro adds."""
    while isinstance(exc, DatasetError):
        assert exc.__cause__ is not None
        exc = exc.__cause__
    return exc
