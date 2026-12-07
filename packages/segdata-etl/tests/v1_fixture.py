"""Stage schema version 1 dataset versions, like the ones published before the pool, for tests.

Imported as ``v1_fixture``: pytest's default import mode puts ``tests/`` on ``sys.path``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from segdata_spec.layout import MANIFEST_NAME, cache_path, dataset_prefix
from segdata_spec.manifest import (
    IngestRef,
    Manifest,
    ParentRef,
    RegistryRef,
    Selection,
    dump_manifest,
    manifest_sha256,
)
from segdata_spec.stage import stage_dataset

# Pool fields that point at nothing: for a staged version whose refs no test reads.
PLACEHOLDER_POOL: dict[str, Any] = {
    "pool": "placeholder",
    "ingests": (IngestRef(group="g", ingest_id="20261101-0000000", sha256="0" * 64),),
    "labels_ingest": RegistryRef(ingest_id="20261101-0000000", sha256="0" * 64),
    "selection": Selection(path="placeholder.yaml", git_sha="0", sha256="0" * 64, policy="latest"),
}


def stage_v1_version(
    stage_dir: Path, *, parents: Sequence[ParentRef] = (), **kwargs: Any
) -> tuple[Manifest, str]:
    """Stage a schema version 1 dataset version with ``parents``; return its manifest and sha256.

    ``kwargs`` go to ``stage_dataset``, which stages schema version 3 only; the manifest is then
    rewritten as version 1.
    """
    staged, _ = stage_dataset(stage_dir, **kwargs, **PLACEHOLDER_POOL)
    manifest = Manifest.model_validate(
        {
            **staged.model_dump(),
            "schema_version": 1,
            "pool": None,
            "ingests": (),
            "labels_ingest": None,
            "selection": None,
            "parents": tuple(parents),
        }
    )
    data = dump_manifest(manifest)
    prefix = dataset_prefix(kwargs["dataset"], kwargs["version"])
    (cache_path(stage_dir, kwargs["bucket"], prefix) / MANIFEST_NAME).write_bytes(data)
    return manifest, manifest_sha256(data)
