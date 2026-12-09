"""``kedro run --pipelines=<name>_raw_ingest`` publishes what ``segdata ingest <name>`` publishes.

Each side writes to its own ``FakeS3`` under the default bucket and prefix. Every object must
match byte for byte, the manifest's ``created_at_utc`` aside, and both sides must write in the
same order, the manifest last.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ingest.raw_trees import (
    CATLIN_CSV_HEADER,
    add_moorea_image,
    jpg_bytes,
    write_benthos_raw,
    write_catlin_tree,
    write_pacific_tree,
)
from kedro_run import run_pipeline
from s3_fake import FakeS3

from segdata_etl import cli
from segdata_etl.common.release import INGEST_BUCKET, ingest_prefix

RELEASE_FILES = ("annotations.parquet", "classes.json", "colors.json", "manifest.json")


def _catlin(root: Path) -> Path:
    return write_catlin_tree(
        root,
        {
            "ATL": f"{CATLIN_CSV_HEADER}\n1,1,1,Sand\n1,2,2,sand\n2,3,3,Turf\n3,1,1,Sand\n",
            "PAC_AUS": f"{CATLIN_CSV_HEADER}\n5,4,4,Algae\n",
        },
        {"ATL/1": jpg_bytes(), "ATL/2": jpg_bytes(), "ATL/3": b"bad", "PAC_AUS/5": jpg_bytes()},
    )


def _moorea(root: Path) -> Path:
    add_moorea_image(root, "2008", "a.jpg", ["1;2;Sand", "3;4;OFF"])
    add_moorea_image(root, "2009", "b.JPG", ["5;6;sand", "7;8;Turf"])
    add_moorea_image(root, "2009", "c.jpg", ["1;1;Turf"], data=b"bad")
    return root


def _pacific(root: Path) -> Path:
    return write_pacific_tree(root)


def _benthos(root: Path) -> Path:
    return write_benthos_raw(root, rs24_mask=np.full((2, 2049), 1, dtype=np.uint8))


# Each dataset's raw tree, and keys under its prefix of an image and, for Benthos, a label mask.
DATASETS: dict[str, tuple[Callable[[Path], Path], tuple[str, ...]]] = {
    "catlin_seaview": (_catlin, ("images/ATL/1.jpg",)),
    "moorea_labeled_corals": (_moorea, ("images/2008/a.jpg",)),
    "pacific_labeled_corals": (_pacific, ("images/heron_reef/reference/img1.JPG",)),
    "benthos_yuval": (_benthos, ("images/RS24/0_0.png", "labels/RS24/0_0.png")),
}
_CREATED_AT = re.compile(rb'"created_at_utc": "[^"]*"')


@pytest.fixture
def clients(monkeypatch: pytest.MonkeyPatch) -> tuple[FakeS3, FakeS3]:
    """The old command's fake and the catalog datasets' fake."""
    old, new = FakeS3(), FakeS3()
    monkeypatch.setattr(cli, "make_s3_client", lambda workers=None: old)
    monkeypatch.setattr("segdata_etl.catalog_datasets.make_s3_client", lambda workers=None: new)
    return old, new


@pytest.fixture(params=list(DATASETS))
def name(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture
def data_dir(name: str, tmp_path: Path) -> Path:
    return DATASETS[name][0](tmp_path / "raw")


def _key(name: str, relative: str) -> str:
    return f"{ingest_prefix(name)}/{relative}"


def _release_file(name: str, file: str) -> str:
    """A release file's name under the prefix: the parquet is ``<name>_annotations.parquet``."""
    return f"{name}_{file}" if file == "annotations.parquet" else file


def _release_key(name: str, file: str) -> str:
    return _key(name, _release_file(name, file))


def _segdata(name: str, data_dir: Path, tmp_path: Path, *, overwrite: bool = False) -> None:
    """Run ``segdata ingest <name>`` with its default bucket and prefix."""
    argv = ["ingest", name, "--data-dir", str(data_dir), "--workers", "1"]
    if name == "benthos_yuval":
        argv += ["--workdir", str(tmp_path / "old-work")]
    assert cli.main([*argv, *(["--overwrite"] if overwrite else [])]) == 0


def _kedro(name: str, data_dir: Path, tmp_path: Path, *, overwrite: bool = False) -> None:
    """Run ``<name>_raw_ingest``."""
    params: dict[str, Any] = {
        "data_dir": str(data_dir),
        "workdir": str(tmp_path / "new-work"),
        "workers": 1,
        "overwrite": overwrite,
    }
    run_pipeline(f"{name}_raw_ingest", params)


def _objects(fake: FakeS3) -> dict[tuple[str, str], bytes]:
    """Every object's bytes, the manifest's ``created_at_utc`` value blanked."""
    return {
        location: _CREATED_AT.sub(b'"created_at_utc": ""', body)
        if location[1].endswith("/manifest.json")
        else body
        for location, body in fake.objects.items()
    }


def _assert_same(name: str, old: FakeS3, new: FakeS3) -> None:
    """Assert both fakes hold the same objects, written in the same order, the manifest last."""
    assert _objects(new) == _objects(old)
    assert new.puts == old.puts
    assert new.puts[-1] == _release_key(name, "manifest.json")


def _ingestion(name: str, fake: FakeS3) -> dict[str, Any]:
    manifest = json.loads(fake.objects[(INGEST_BUCKET, _release_key(name, "manifest.json"))])
    ingestion: dict[str, Any] = manifest["ingestion"]
    return ingestion


def _seed(fakes: tuple[FakeS3, ...], name: str, relatives: list[str]) -> None:
    for fake in fakes:
        for relative in relatives:
            fake.put(INGEST_BUCKET, _key(name, relative), b"stale")


def test_a_first_run_publishes_the_same_release(
    clients: tuple[FakeS3, FakeS3], name: str, data_dir: Path, tmp_path: Path
) -> None:
    old, new = clients
    _segdata(name, data_dir, tmp_path)
    _kedro(name, data_dir, tmp_path)

    _assert_same(name, old, new)
    assert _ingestion(name, new)["images_uploaded"] > 0


def test_a_rerun_skips_the_stored_images_and_counts_the_same_uploads(
    clients: tuple[FakeS3, FakeS3], name: str, data_dir: Path, tmp_path: Path
) -> None:
    old, new = clients
    _segdata(name, data_dir, tmp_path)
    _kedro(name, data_dir, tmp_path)
    # An interrupted publish: the release files and one stored file of each group are missing.
    for fake in clients:
        for file in RELEASE_FILES:
            del fake.objects[(INGEST_BUCKET, _release_key(name, file))]
        for relative in DATASETS[name][1]:
            del fake.objects[(INGEST_BUCKET, _key(name, relative))]
        fake.calls.clear()

    _segdata(name, data_dir, tmp_path)
    _kedro(name, data_dir, tmp_path)

    _assert_same(name, old, new)
    ingestion = _ingestion(name, new)
    assert ingestion["images_uploaded"] == 1
    if name == "benthos_yuval":
        assert ingestion["details"]["labels_uploaded"] == 1


def test_an_existing_release_is_refused_before_the_raw_tree_is_read(
    clients: tuple[FakeS3, FakeS3], name: str, data_dir: Path, tmp_path: Path
) -> None:
    old, new = clients
    _seed(clients, name, ["manifest.json"])

    with pytest.raises(FileExistsError, match="manifest.json.*--overwrite"):
        _segdata(name, data_dir, tmp_path)
    with pytest.raises(FileExistsError, match="manifest.json.*--overwrite"):
        _kedro(name, data_dir, tmp_path)

    assert _objects(new) == _objects(old)
    assert list(new.objects) == [(INGEST_BUCKET, _key(name, "manifest.json"))]
    assert not (tmp_path / "new-work").exists()


def test_overwrite_rewrites_the_release_and_refreshes_benthos_labels(
    clients: tuple[FakeS3, FakeS3], name: str, data_dir: Path, tmp_path: Path
) -> None:
    old, new = clients
    stored = list(DATASETS[name][1])
    _seed(clients, name, [*(_release_file(name, file) for file in RELEASE_FILES), *stored])

    _segdata(name, data_dir, tmp_path, overwrite=True)
    _kedro(name, data_dir, tmp_path, overwrite=True)

    _assert_same(name, old, new)
    for file in RELEASE_FILES:
        assert new.objects[(INGEST_BUCKET, _release_key(name, file))] != b"stale"
    image, *labels = stored
    assert new.objects[(INGEST_BUCKET, _key(name, image))] == b"stale"
    for label in labels:
        assert new.objects[(INGEST_BUCKET, _key(name, label))] != b"stale"
    if name == "benthos_yuval":
        assert _ingestion(name, new)["details"]["labels_uploaded"] == 3
