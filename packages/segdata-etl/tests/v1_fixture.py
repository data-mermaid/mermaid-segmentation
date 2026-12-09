"""Stage dataset versions of the manifest shapes ``stage_dataset`` does not write, for tests.

Imported as ``v1_fixture``: pytest's default import mode puts ``tests/`` on ``sys.path``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from segdata_spec.layout import MANIFEST_NAME, cache_path, dataset_prefix
from segdata_spec.manifest import Manifest, ParentRef, dump_manifest, manifest_sha256
from segdata_spec.stage import stage_dataset


def rewrite_staged_manifest(
    stage_dir: Path, bucket: str, staged: Manifest, **updates: Any
) -> tuple[Manifest, str]:
    """Replace a staged version's manifest with ``staged`` updated by ``updates``.

    Returns the new manifest and its sha256.
    """
    manifest = Manifest.model_validate({**staged.model_dump(), **updates})
    data = dump_manifest(manifest)
    prefix = dataset_prefix(staged.dataset, staged.version)
    (cache_path(stage_dir, bucket, prefix) / MANIFEST_NAME).write_bytes(data)
    return manifest, manifest_sha256(data)


def stage_v1_version(
    stage_dir: Path, *, parents: Sequence[ParentRef] = (), **kwargs: Any
) -> tuple[Manifest, str]:
    """Stage a schema version 1 dataset version with ``parents``; return its manifest and sha256.

    ``kwargs`` go to ``stage_dataset``, which stages no parents.
    """
    staged, sha = stage_dataset(stage_dir, **kwargs)
    if not parents:
        return staged, sha
    return rewrite_staged_manifest(stage_dir, kwargs["bucket"], staged, parents=tuple(parents))
