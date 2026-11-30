"""Download pinned dataset and taxonomy versions into a local cache, verifying every file."""

from __future__ import annotations

import hashlib
import io
import os
import uuid
from collections import deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from botocore.exceptions import ClientError
from PIL import Image, UnidentifiedImageError

from segdata_spec import DATASET_BUCKET
from segdata_spec._marker import SyncMarker, dump_feature_marker, dump_marker, new_marker_path
from segdata_spec.errors import (
    ChecksumMismatch,
    FeatureIndexInvalid,
    FeatureMissing,
    ImageChanged,
    ImageMissing,
    ImageUndecodable,
    ManifestNotFound,
    PinMismatch,
    PublishRefused,
)
from segdata_spec.layout import (
    FEATURE_INDEX_NAME,
    MANIFEST_NAME,
    TABLES_MARKER_ID,
    cache_path,
    dataset_prefix,
    feature_set_prefix,
    resize_id,
    resized_cache_path,
    synced_feature_marker_dir,
    synced_marker_dir,
    taxonomy_prefix,
)
from segdata_spec.manifest import (
    FeatureSetManifest,
    FeatureSetPin,
    FileEntry,
    ImageStore,
    Manifest,
    Pin,
    TaxonomyManifest,
    _check_dataset_pin,
    check_file_entry,
)
from segdata_spec.resize import ResizeSpec, resize_image, resize_mask, scaled_size
from segdata_spec.s3 import (
    crc64nvme_b64,
    get_bytes,
    is_not_found,
    is_precondition_failed,
    norm_etag,
)
from segdata_spec.schema import IMAGES_TABLE

_IMAGE_COLUMNS = [
    "image_id",
    "key",
    "etag",
    "size",
    "crc64nvme",
    "width",
    "height",
    "mask_key",
    "mask_etag",
    "mask_size",
    "mask_crc64nvme",
]

# Rows submitted to the pool per worker ahead of the row being consumed.
_IN_FLIGHT_PER_WORKER = 4


@dataclass(frozen=True)
class DatasetSyncResult:
    """What ``sync`` did for one dataset pin.

    ``resize`` is the spec applied to the dataset's images, or None when they were cached as is.
    ``skipped`` holds the ids of images left out of the resized cache because Pillow could not
    decode the original (or its mask).
    """

    version: str
    manifest_sha256: str
    resize: ResizeSpec | None = None
    skipped: frozenset[str] = frozenset()


@dataclass(frozen=True)
class SyncResult:
    """Per-dataset results, keyed like the ``pins`` argument, and the taxonomy pin synced."""

    datasets: dict[str, DatasetSyncResult]
    taxonomy: Pin | None


@dataclass(frozen=True)
class FeatureSyncResult:
    """What ``sync_feature_set`` cached: the set manifest, its index and each synced file."""

    manifest: FeatureSetManifest
    index: pa.Table
    paths: Mapping[str, Path]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    """Write via a temp file in the same directory so a reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    # O_EXCL refuses an existing name; the kernel applies the process umask to the 0o666 mode.
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _fetch_file(
    client: Any,
    cache_dir: Path,
    bucket: str,
    key: str,
    verify: Callable[[bytes, str], None],
) -> bytes:
    """Return the file's bytes from the cache or S3, after ``verify`` accepts them.

    ``verify(data, where)`` raises on bytes it refuses, naming ``where``: the cache path for a
    cached file, the S3 URI for a download. A cached file is verified and never re-downloaded; a
    downloaded file is cached only once it verifies.
    """
    path = cache_path(cache_dir, bucket, key)
    if path.exists():
        data = path.read_bytes()
        verify(data, f"cached file {path}")
        return data
    data = get_bytes(client, bucket, key)
    verify(data, f"s3://{bucket}/{key}")
    _write_atomic(path, data)
    return bytes(data)


def _pin_verifier(expected_sha256: str) -> Callable[[bytes, str], None]:
    """Return a verifier that raises ``PinMismatch`` on bytes whose sha256 is not ``expected_sha256``."""

    def verify(data: bytes, where: str) -> None:
        if _sha256(data) != expected_sha256:
            raise PinMismatch(f"{where} does not match its expected sha256")

    return verify


def _entry_verifier(entry: FileEntry) -> Callable[[bytes, str], None]:
    """Return a verifier that raises ``ChecksumMismatch`` on bytes that differ from ``entry``."""

    def verify(data: bytes, where: str) -> None:
        check_file_entry(entry, data, where)

    return verify


def _fetch_tables(
    client: Any, cache_dir: Path, bucket: str, prefix: str, files: Mapping[str, FileEntry]
) -> dict[str, bytes]:
    return {
        name: _fetch_file(
            client,
            cache_dir,
            bucket,
            prefix + name,
            _entry_verifier(entry),
        )
        for name, entry in files.items()
    }


def _object_problem(data: bytes, etag: str, size: int, crc64nvme: str | None) -> str | None:
    """Describe how ``data`` disagrees with the recorded size, ETag and CRC64NVME, or return None.

    A multipart ETag (``<hash>-<parts>``) is not an MD5 of the content, so the CRC64NVME is the
    content check for those. A ``crc64nvme`` of None skips the CRC check.
    """
    if len(data) != size:
        return f"size {len(data)} differs from the recorded {size}"
    bare = norm_etag(etag)
    if "-" not in bare and hashlib.md5(data, usedforsecurity=False).hexdigest() != bare:
        return f"MD5 differs from the recorded ETag {bare}"
    if crc64nvme is not None:
        computed = crc64nvme_b64(data)
        if computed != crc64nvme:
            return f"CRC64NVME {computed} differs from the recorded {crc64nvme}"
    return None


def _download_object(client: Any, bucket: str, key: str, etag: str) -> bytes:
    try:
        data: bytes = client.get_object(Bucket=bucket, Key=key, IfMatch=etag)["Body"].read()
    except ClientError as exc:
        if is_precondition_failed(exc):
            raise ImageChanged(f"s3://{bucket}/{key} no longer matches ETag {etag}") from exc
        if is_not_found(exc):
            raise ImageMissing(f"s3://{bucket}/{key} does not exist") from exc
        raise
    return data


def _sync_object(
    client: Any,
    cache_dir: Path,
    bucket: str,
    key: str,
    etag: str,
    size: int,
    crc64nvme: str | None,
) -> None:
    """Verify a cached image or mask, or download, verify and cache it."""
    path = cache_path(cache_dir, bucket, key)
    if path.exists():
        problem = _object_problem(path.read_bytes(), etag, size, crc64nvme)
        if problem:
            raise ChecksumMismatch(f"cached file {path}: {problem}")
        return
    data = _download_object(client, bucket, key, etag)
    problem = _object_problem(data, etag, size, crc64nvme)
    if problem:
        raise ChecksumMismatch(f"downloaded s3://{bucket}/{key}: {problem}")
    _write_atomic(path, data)


def _output_size(output: bytes | Path) -> tuple[int, int]:
    """Read a resized output's pixel ``(width, height)`` from its header.

    A ``Path`` is opened lazily, so only the header is read.
    """
    source = io.BytesIO(output) if isinstance(output, bytes) else output
    with Image.open(source, formats=("JPEG", "PNG")) as img:
        return img.size


def _verify_cached_size(output: Path, expected_size: tuple[int, int]) -> None:
    """Raise ``ChecksumMismatch`` unless the cached ``output``'s header size is ``expected_size``."""
    try:
        actual = _output_size(output)
    except (UnidentifiedImageError, OSError) as exc:
        raise ChecksumMismatch(f"cached file {output}: unreadable image header: {exc}") from exc
    if actual != expected_size:
        raise ChecksumMismatch(
            f"cached file {output}: pixel size {actual[0]}x{actual[1]}, "
            f"expected {expected_size[0]}x{expected_size[1]}"
        )


def _transform_decoded(
    transform: Callable[[bytes], bytes], data: bytes, bucket: str, key: str
) -> bytes:
    """Apply ``transform``, raising ``ImageUndecodable`` when Pillow cannot decode ``data``."""
    try:
        return transform(data)
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageUndecodable(f"s3://{bucket}/{key}: {exc}") from exc


def _sync_resized_object(
    client: Any,
    cache_dir: Path,
    spec: ResizeSpec,
    obj: tuple[str, str, int, str | None],
    bucket: str,
    transform: Callable[[bytes], bytes],
    expected_size: tuple[int, int],
) -> None:
    """Check a cached resized object's pixel size, or download, verify, transform and cache it.

    ``expected_size`` is the pixel size the output must have, on a cache hit and after the
    transform. A cache hit reads only the output's header and never downloads.
    """
    key, etag, size, crc64nvme = obj
    output = resized_cache_path(cache_dir, spec, bucket, key)
    if output.exists():
        _verify_cached_size(output, expected_size)
        return
    data = _download_object(client, bucket, key, etag)
    problem = _object_problem(data, etag, size, crc64nvme)
    if problem:
        raise ChecksumMismatch(f"downloaded s3://{bucket}/{key}: {problem}")
    resized = _transform_decoded(transform, data, bucket, key)
    actual = _output_size(resized)
    if actual != expected_size:
        raise ChecksumMismatch(
            f"downloaded s3://{bucket}/{key}: resized to {actual[0]}x{actual[1]}, "
            f"expected {expected_size[0]}x{expected_size[1]}"
        )
    _write_atomic(output, resized)


def _sync_row(
    client: Any,
    cache_dir: Path,
    store: ImageStore,
    spec: ResizeSpec | None,
    row: Mapping[str, Any],
) -> str | None:
    """Sync one row's image and mask, resized per ``spec`` or as is when it is None.

    Returns the row's ``image_id`` when a resize finds an original that matches its record but
    does not decode; the row is then left out of the resized cache. Returns None otherwise.
    """
    objects = [(store.prefix + key, etag, size, crc) for key, etag, size, crc in _row_objects(row)]
    if spec is None:
        for key, etag, size, crc in objects:
            _sync_object(client, cache_dir, store.bucket, key, etag, size, crc)
        return None
    expected = scaled_size(row["width"], row["height"], spec)
    transforms: list[Callable[[bytes], bytes]] = [partial(resize_image, spec=spec)]
    if row["mask_key"] is not None:
        transforms.append(partial(resize_mask, size=expected))
    try:
        for obj, transform in zip(objects, transforms, strict=True):
            _sync_resized_object(client, cache_dir, spec, obj, store.bucket, transform, expected)
    except ImageUndecodable:
        return str(row["image_id"])
    return None


def _row_objects(row: Mapping[str, Any]) -> list[tuple[str, str, int, str | None]]:
    """Return ``(key, etag, size, crc64nvme)`` for the row's image and, when it has one, its mask."""
    objects = [(row["key"], row["etag"], row["size"], row["crc64nvme"])]
    if row["mask_key"] is not None:
        objects.append((row["mask_key"], row["mask_etag"], row["mask_size"], row["mask_crc64nvme"]))
    return objects


def _select_groups(images: pa.Table, groups: Collection[str] | None) -> pa.Table:
    if groups is None:
        return images
    value_set = pa.array(sorted(groups), pa.string())
    return images.filter(pc.is_in(images.column("group"), value_set=value_set))


def _check_selection(
    selection: Mapping[str, Collection[str] | None], images: Mapping[str, pa.Table]
) -> None:
    """Raise ``ValueError`` naming each selected dataset or group that does not exist."""
    unknown = sorted(set(selection) - set(images))
    if unknown:
        raise ValueError(f"selection names datasets that are not pinned: {unknown}")
    for name, groups in selection.items():
        if groups is None:
            continue
        present = set(pc.unique(images[name].column("group")).to_pylist())
        absent = sorted(set(groups) - present)
        if absent:
            raise ValueError(f"selection names groups absent from dataset {name!r}: {absent}")


def _check_resize(resize: Mapping[str, ResizeSpec | None], pins: Mapping[str, Pin]) -> None:
    unknown = sorted(set(resize) - set(pins))
    if unknown:
        raise ValueError(f"resize names datasets that are not pinned: {unknown}")


def _resolve_max_workers(max_workers: int | None) -> int:
    if max_workers is None:
        return min(8, os.cpu_count() or 1)
    if max_workers < 1:
        raise ValueError(f"max_workers must be at least 1, got {max_workers}")
    return max_workers


def _ordered_futures(
    pool: ThreadPoolExecutor,
    work: Callable[[dict[str, Any]], Any],
    rows: Iterable[dict[str, Any]],
    window: int,
) -> Iterator[tuple[dict[str, Any], Future[Any]]]:
    """Yield ``(row, future)`` in row order, with at most ``window`` rows submitted at once."""
    pending: deque[tuple[dict[str, Any], Future[Any]]] = deque()
    for row in rows:
        pending.append((row, pool.submit(work, row)))
        if len(pending) >= window:
            yield pending.popleft()
    while pending:
        yield pending.popleft()


def _collect(outcomes: Iterable[tuple[dict[str, Any], Future[Any]]]) -> list[Any]:
    """Wait on each row in order, raising the first failure; return the non-None results."""
    results = []
    for _, future in outcomes:
        result = future.result()
        if result is not None:
            results.append(result)
    return results


def _sync_images(
    client: Any,
    cache_dir: Path,
    store: ImageStore,
    images: pa.Table,
    spec: ResizeSpec | None,
    max_workers: int,
) -> frozenset[str]:
    """Sync every image and mask in ``images`` on a worker pool; return the skipped image ids.

    Results are consumed in row order, so the error raised matches a serial run.
    """
    work = partial(_sync_row, client, cache_dir, store, spec)
    rows = images.select(_IMAGE_COLUMNS).to_pylist()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        try:
            outcomes = _ordered_futures(pool, work, rows, _IN_FLIGHT_PER_WORKER * max_workers)
            return frozenset(_collect(outcomes))
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def _images_table(table_bytes: Mapping[str, bytes]) -> pa.Table:
    return pq.read_table(io.BytesIO(table_bytes[IMAGES_TABLE]))


def _dataset_result(
    pin: Pin, spec: ResizeSpec | None, skipped: frozenset[str] = frozenset()
) -> DatasetSyncResult:
    return DatasetSyncResult(
        version=pin.version, manifest_sha256=pin.manifest_sha256, resize=spec, skipped=skipped
    )


def _check_marker_arguments(
    resize: ResizeSpec | None, groups: Collection[str] | None, namespace: str | None
) -> None:
    if namespace is None:
        return
    if namespace != TABLES_MARKER_ID:
        raise ValueError(f"marker namespace {namespace!r} must be None or {TABLES_MARKER_ID!r}")
    if resize is not None or groups is None or len(groups) > 0:
        raise ValueError(f"a {TABLES_MARKER_ID} marker takes no resize spec and no groups")


def write_sync_marker(
    cache_dir: Path,
    bucket: str,
    pin: Pin,
    resize: ResizeSpec | None,
    groups: Collection[str] | None,
    *,
    namespace: str | None = None,
    skipped: frozenset[str] = frozenset(),
) -> Path:
    """Write a new sync marker file for ``pin`` into the cache; existing markers are untouched.

    The marker records ``resize``, the synced ``groups`` (None means all groups) and the
    ``skipped`` image ids. ``namespace`` names the marker namespace and defaults to the
    resize id of ``resize``.

    Returns:
        The path of the marker file written.

    Raises:
        ValueError: namespace is neither None nor the tables namespace, or a tables marker is
            given a resize spec or groups.
    """
    _check_marker_arguments(resize, groups, namespace)
    directory = synced_marker_dir(
        cache_dir, namespace or resize_id(resize), bucket, pin.name, pin.version
    )
    marker = SyncMarker(resize, None if groups is None else frozenset(groups), skipped)
    path = new_marker_path(directory)
    _write_atomic(path, dump_marker(marker))
    return path


def _fetch_manifest(
    client: Any, cache_dir: Path, bucket: str, prefix: str, expected_sha256: str
) -> bytes:
    key = prefix + MANIFEST_NAME
    try:
        return _fetch_file(client, cache_dir, bucket, key, _pin_verifier(expected_sha256))
    except ClientError as exc:
        if not is_not_found(exc):
            raise
        raise ManifestNotFound(f"s3://{bucket}/{key}") from exc


def check_published_manifest(
    client: Any, bucket: str, pin: Pin, *, taxonomy: bool = False
) -> bytes:
    """Return ``pin``'s manifest bytes from ``bucket`` once their sha256 equals the pinned one.

    Reads only: nothing is cached and no table or image is fetched. ``taxonomy`` selects the
    taxonomy prefix instead of the dataset prefix.

    Raises:
        ManifestNotFound: The manifest object is absent; the message is its s3:// URI.
        PinMismatch: The manifest's sha256 differs from ``pin.manifest_sha256``.
        botocore.exceptions.ClientError: Any S3 error other than not-found.
    """
    prefix = taxonomy_prefix if taxonomy else dataset_prefix
    key = prefix(pin.name, pin.version) + MANIFEST_NAME
    try:
        data = get_bytes(client, bucket, key)
    except ClientError as exc:
        if not is_not_found(exc):
            raise
        raise ManifestNotFound(f"s3://{bucket}/{key}") from exc
    actual = _sha256(data)
    if actual != pin.manifest_sha256:
        raise PinMismatch(
            f"manifest s3://{bucket}/{key} has sha256 {actual}, but the pin expects "
            f"{pin.manifest_sha256}"
        )
    return data


def require_published_taxonomy(client: Any, bucket: str, pin: Pin) -> None:
    """Refuse unless ``bucket`` holds the pinned taxonomy manifest with the pinned sha256.

    ``sync`` trusts a cached manifest, so without this check a staged, unpublished taxonomy in
    ``--cache-dir`` would pass. ``segdata taxonomy`` names a staged version with its final published
    name, so a staged pin equals the published pin once ``segdata promote --taxonomy`` has run; this
    build-time check and that promote are the guard.

    Raises:
        PublishRefused: The manifest is absent from ``bucket`` or does not match the pin.
    """
    try:
        check_published_manifest(client, bucket, pin, taxonomy=True)
    except ManifestNotFound as exc:
        raise PublishRefused(
            f"taxonomy {pin.name} {pin.version} is not published in {bucket}; "
            "publish it before staging a dataset"
        ) from exc
    except PinMismatch as exc:
        raise PublishRefused(
            f"taxonomy manifest in {bucket} does not match its pin: {exc}"
        ) from exc


def _fetch_dataset_tables(
    client: Any,
    pins: Mapping[str, Pin],
    cache_dir: Path,
    bucket: str,
    taxonomy: Pin | None,
) -> tuple[dict[str, Manifest], dict[str, pa.Table]]:
    """Fetch and verify every manifest, then the taxonomy manifest, then every table.

    Returns each dataset's manifest and its images table, keyed by name.
    """
    manifests = {
        name: Manifest.model_validate_json(
            _fetch_manifest(
                client,
                cache_dir,
                bucket,
                dataset_prefix(pin.name, pin.version),
                pin.manifest_sha256,
            )
        )
        for name, pin in pins.items()
    }
    tax_files: Mapping[str, FileEntry] = {}
    if taxonomy is not None:
        tax_bytes = _fetch_manifest(
            client,
            cache_dir,
            bucket,
            taxonomy_prefix(taxonomy.name, taxonomy.version),
            taxonomy.manifest_sha256,
        )
        tax_files = TaxonomyManifest.model_validate_json(tax_bytes).files
    images = {
        name: _images_table(
            _fetch_tables(
                client,
                cache_dir,
                bucket,
                dataset_prefix(pin.name, pin.version),
                manifests[name].files,
            )
        )
        for name, pin in pins.items()
    }
    if taxonomy is not None:
        _fetch_tables(
            client, cache_dir, bucket, taxonomy_prefix(taxonomy.name, taxonomy.version), tax_files
        )
    return manifests, images


def _run_check_split(
    images: Mapping[str, pa.Table], check_split: Callable[[str, set[str]], None] | None
) -> None:
    if check_split is None:
        return
    for name, table in images.items():
        check_split(name, set(pc.unique(table.column("group")).to_pylist()))


def sync_tables(
    client: Any,
    pins: Mapping[str, Pin],
    cache_dir: Path,
    *,
    bucket: str = DATASET_BUCKET,
    taxonomy: Pin | None = None,
    check_split: Callable[[str, set[str]], None] | None = None,
) -> SyncResult:
    """Sync pinned versions' manifests and tables, and no image or mask.

    Manifests, tables and the taxonomy are fetched and verified as ``sync`` does, and
    ``check_split`` runs per dataset before any marker is written. The marker file for each
    dataset goes to ``<cache_dir>/synced/tables/<bucket>/<dataset>/<version>/``, recording no
    groups; ``open_tables`` reads such a version and ``open_version`` does not.

    Raises:
        ManifestNotFound: A manifest is absent from the bucket; the message is its s3:// URI.
        PinMismatch: A manifest, downloaded or cached, differs from its pin.
        ChecksumMismatch: A table, downloaded or cached, differs from its record.
        ValueError: A published key would leave the cache.
    """
    _, images = _fetch_dataset_tables(client, pins, cache_dir, bucket, taxonomy)
    _run_check_split(images, check_split)
    results: dict[str, DatasetSyncResult] = {}
    for name, pin in pins.items():
        write_sync_marker(cache_dir, bucket, pin, None, (), namespace=TABLES_MARKER_ID)
        results[name] = _dataset_result(pin, None)
    return SyncResult(datasets=results, taxonomy=taxonomy)


def sync(
    client: Any,
    pins: Mapping[str, Pin],
    cache_dir: Path,
    *,
    bucket: str,
    selection: Mapping[str, Collection[str] | None] | None = None,
    check_split: Callable[[str, set[str]], None] | None = None,
    taxonomy: Pin | None = None,
    resize: Mapping[str, ResizeSpec | None] | None = None,
    max_workers: int | None = None,
) -> SyncResult:
    """Sync pinned versions into ``<cache_dir>/<bucket>/<key>``, verifying every file.

    Every manifest, then every table, then the selection and ``resize`` checks, then
    ``check_split`` per dataset, all precede the first image. A dataset absent from ``selection``
    syncs all groups.

    A dataset with a spec in ``resize`` caches each image resized per the spec, and each mask
    resized to its image's scaled size, at ``<cache_dir>/resized/<spec.id>/<bucket>/<key>``; the
    original is not cached.

    After a dataset's images and tables verify, a new marker file in
    ``<cache_dir>/synced/<spec.id or original>/<bucket>/<dataset>/<version>/`` records the
    spec, the synced groups (``"all"`` for no selection) and the skipped image ids. Each sync adds
    its own file and never reads or changes the others; ``open_version`` unions them and requires
    at least one.
    A cached resized output is checked by its header pixel size and never re-downloaded. A dataset
    absent from ``resize``, or mapped to None, caches the original bytes.

    An original (or its mask) that matches its record but that Pillow cannot decode, such as a
    truncated JPEG, is skipped rather than failing the sync: the image gets no resized output,
    its id goes into the marker and ``DatasetSyncResult.skipped``, and ``open_version`` leaves the
    image and its points out. A later sync downloads it again and skips it again.

    Images and masks are synced on ``max_workers`` threads (default ``min(8, os.cpu_count())``),
    with results taken in row order, so the error raised matches a serial run. Configure ``client`` with ``max_pool_connections`` of at least ``max_workers``.

    Raises:
        ManifestNotFound: A manifest is absent from the bucket; the message is its s3:// URI.
        PinMismatch: A manifest, downloaded or cached, differs from its pin.
        ChecksumMismatch: A table, image or mask, downloaded or cached, differs from its record,
            or a resized output, cached or new, has a header that cannot be read or a pixel size
            that differs from the size scaled from its row's ``width`` and ``height``.
        ImageChanged: An image or mask no longer matches its recorded ETag.
        ImageMissing: An image or mask is absent.
        ValueError: ``max_workers`` is below 1; ``selection`` names
            a dataset not in ``pins`` or a group absent from its dataset, or ``resize`` names a
            dataset not in ``pins`` (raised before any image); or a published key would leave
            the cache.
        PIL.Image.DecompressionBombError: An original to resize is above twice Pillow's
            ``Image.MAX_IMAGE_PIXELS``; one between the limit and twice it only warns.
    """
    workers = _resolve_max_workers(max_workers)
    selection = selection or {}
    resize = resize or {}
    manifests, images = _fetch_dataset_tables(client, pins, cache_dir, bucket, taxonomy)
    _check_selection(selection, images)
    _check_resize(resize, pins)
    _run_check_split(images, check_split)
    results: dict[str, DatasetSyncResult] = {}
    for name, pin in pins.items():
        skipped = _sync_images(
            client,
            cache_dir,
            manifests[name].image_store,
            _select_groups(images[name], selection.get(name)),
            resize.get(name),
            workers,
        )
        write_sync_marker(
            cache_dir, bucket, pin, resize.get(name), selection.get(name), skipped=skipped
        )
        results[name] = _dataset_result(pin, resize.get(name), skipped)
    return SyncResult(datasets=results, taxonomy=taxonomy)


def _select_features(index: pa.Table, image_ids: Collection[str] | None) -> pa.Table:
    """Return the index rows of ``image_ids`` (all rows for None).

    Raises:
        FeatureIndexInvalid: An id is not in the index.
    """
    if image_ids is None:
        return index
    absent = sorted(set(image_ids) - set(index.column("image_id").to_pylist()))
    if absent:
        raise FeatureIndexInvalid(f"image ids not in the feature index: {absent}")
    value_set = pa.array(sorted(set(image_ids)), pa.string())
    return index.filter(pc.is_in(index.column("image_id"), value_set=value_set))


def _sync_feature(client: Any, cache_dir: Path, bucket: str, row: Mapping[str, Any]) -> None:
    """Verify or download one feature file, raising ``FeatureMissing`` when it is absent."""
    try:
        _sync_object(
            client, cache_dir, bucket, row["key"], row["etag"], row["size"], row["crc64nvme"]
        )
    except ImageMissing as exc:
        raise FeatureMissing(f"s3://{bucket}/{row['key']} does not exist") from exc


def _sync_features(
    client: Any, cache_dir: Path, bucket: str, rows: list[dict[str, Any]], max_workers: int
) -> None:
    """Sync each row's feature file on a worker pool, raising the earliest row's failure."""
    work = partial(_sync_feature, client, cache_dir, bucket)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        try:
            outcomes = _ordered_futures(pool, work, rows, _IN_FLIGHT_PER_WORKER * max_workers)
            _collect(outcomes)
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def sync_feature_set(
    client: Any,
    pin: FeatureSetPin,
    cache_dir: Path,
    *,
    bucket: str = DATASET_BUCKET,
    image_ids: Collection[str] | None = None,
    max_workers: int | None = None,
) -> FeatureSyncResult:
    """Sync a feature set of ``pin``'s version into ``<cache_dir>/<bucket>/<key>``.

    The set manifest under ``datasets/<d>/<v>/features/<family>/`` and its ``index.parquet``
    are fetched and verified before any feature file. Each selected feature file is then verified
    against its index row (size, ETag, and CRC64NVME when recorded), on ``max_workers`` threads.
    A new marker file in ``<cache_dir>/synced/features/<family>/<bucket>/<dataset>/<version>/``
    records the set's sha256 and the synced ids (``"all"`` for no selection).

    Args:
        client: A boto3 S3 client.
        pin: The feature set: its dataset version, family and manifest sha256.
        cache_dir: The local cache root.
        bucket: The dataset bucket.
        image_ids: The images whose features to sync; None syncs every indexed image.
        max_workers: Download threads; default ``min(8, os.cpu_count())``.

    Returns:
        The set manifest, its index, and the cached path of each synced feature by image id.

    Raises:
        ValueError: ``max_workers`` is below 1, the pin's ``family`` is not a key segment, or a key would
            leave the cache.
        PinMismatch: The set manifest, downloaded or cached, differs from the pin's ``manifest_sha256``,
            or records a dataset manifest sha256 other than the pin's dataset.
        ChecksumMismatch: The index differs from its manifest entry, or a feature file,
            downloaded or cached, differs from its index row.
        ManifestNotFound: The set manifest is absent from the bucket; the message is its s3:// URI.
        FeatureIndexInvalid: ``image_ids`` names an image not in the index.
        FeatureMissing: A selected feature file is absent.
        ImageChanged: A feature file no longer matches its indexed ETag.
    """
    workers = _resolve_max_workers(max_workers)
    dataset, family = pin.dataset, pin.family
    prefix = feature_set_prefix(dataset.name, dataset.version, family)
    manifest = FeatureSetManifest.model_validate_json(
        _fetch_manifest(client, cache_dir, bucket, prefix, pin.manifest_sha256)
    )
    _check_dataset_pin(manifest, dataset)
    index = pq.read_table(
        io.BytesIO(
            _fetch_tables(client, cache_dir, bucket, prefix, manifest.files)[FEATURE_INDEX_NAME]
        )
    )
    rows = (
        _select_features(index, image_ids)
        .select(["image_id", "key", "etag", "size", "crc64nvme"])
        .to_pylist()
    )
    _sync_features(client, cache_dir, bucket, rows, workers)
    directory = synced_feature_marker_dir(cache_dir, family, bucket, dataset.name, dataset.version)
    _write_atomic(new_marker_path(directory), dump_feature_marker(pin.manifest_sha256, image_ids))
    return FeatureSyncResult(
        manifest=manifest,
        index=index,
        paths={row["image_id"]: cache_path(cache_dir, bucket, row["key"]) for row in rows},
    )
