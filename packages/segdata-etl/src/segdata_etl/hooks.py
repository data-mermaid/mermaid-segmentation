"""Kedro hooks: record the ``kedro run`` line that shaped a run's outputs as ``run_command``."""

from __future__ import annotations

import shlex
from typing import Any

from kedro.framework.hooks import hook_impl
from kedro.io import CatalogProtocol
from kedro.pipeline import Pipeline

# Runtime params that change how a run reads or how fast, never what it stages.
UNRECORDED_PARAMS = frozenset({"cache_dir", "workers"})


def run_command(pipeline_names: list[str], runtime_params: dict[str, Any]) -> str:
    """Rebuild ``kedro run`` from the pipelines and the runtime params that shape the outputs."""
    params = ",".join(
        f"{key}={value}"
        for key, value in sorted(runtime_params.items())
        if key not in UNRECORDED_PARAMS
    )
    return shlex.join(
        ["kedro", "run", f"--pipelines={','.join(pipeline_names)}", f"--params={params}"]
    )


class ProvenanceHooks:
    """Put the run's command line in the catalog as the ``run_command`` dataset."""

    @hook_impl
    def before_pipeline_run(
        self, run_params: dict[str, Any], pipeline: Pipeline, catalog: CatalogProtocol
    ) -> None:
        """Add ``run_command`` before the first node runs."""
        catalog["run_command"] = run_command(
            run_params["pipeline_names"], run_params["runtime_params"]
        )
