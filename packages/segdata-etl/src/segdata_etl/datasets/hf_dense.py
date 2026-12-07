"""Shared pool ingest for dense datasets staged from a pinned Hugging Face revision.

The ingest streams parquet shards in small batches, keys each image and mask through its group's
pool index, writes those not yet pooled to the stage unchanged, and stages one dense pool part per
group with ``stage_ingest``. Changed bytes get a ``~<crc8>`` key, so a published object is never
replaced. Nothing is written to S3; each part's ``uploads.jsonl`` lists its staged files for
``segdata promote --pool``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
import shlex
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image

from segdata_etl.common.cli_flags import pin_command_parts, pin_flags
from segdata_etl.common.copy_plan import ImageHeader, StagedFile, stage_bytes
from segdata_etl.common.labels import (
    TaxonomyNameIndex,
    label_mapping_record,
    load_taxonomy,
    resolve_taxonomy_name,
    taxonomy_name_index,
    taxonomy_pin_from_args,
)
from segdata_etl.common.s3_objects import (
    EXTENSIONS,
    image_size,
    md5_hex,
    sniff_media_type,
)
from segdata_etl.common.stage import DEFAULT_CACHE_DIR
from segdata_etl.label_maps.curated import curated_source, load_curated
from segdata_etl.pool.index import (
    IMAGE_COLUMNS,
    MASK_COLUMNS,
    PoolIndex,
    group_index,
    pool_keys,
    stored_ids,
)
from segdata_etl.pool.ingest import split_by_group, stage_ingest
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import publishable_repo
from segdata_spec.layout import image_prefix
from segdata_spec.manifest import ImageStore, SourceInfo
from segdata_spec.s3 import crc64nvme_b64
from segdata_spec.schema import IMAGES_SCHEMA, LABEL_COUNTS_SCHEMA, LABELS_SCHEMA

logger = logging.getLogger(__name__)

BATCH_SIZE = 16
MASK_SUFFIX = "_label.png"

# A directory holding ``<dataset>.csv`` in place of the packaged curated maps.
CURATED_ROOT: Path | None = None

_PNG = "image/png"
# Pillow modes that decode to a 2-D integer array of label ids.
_ID_MODES = frozenset({"L", "P", "I;16", "I"})


@dataclass(frozen=True)
class RowInfo:
    """What identifies one source row: its group, file stem and the dataset-specific extras."""

    group: str
    stem: str
    source_name: str
    attrs: dict[str, str]


@dataclass(frozen=True)
class DenseSource:
    """A Hugging Face dataset and the dataset-specific reading of its rows and vocabulary."""

    dataset: str
    repo: str
    revision: str
    license: str
    citation: str
    vocab_file: str
    shard_dir: str  # every parquet under this directory must match shard_pattern
    shard_pattern: re.Pattern[str]  # group 1 is the split name the shard holds
    meta_columns: tuple[str, ...]
    parse_vocab: Callable[[bytes], dict[int, str]]
    describe: Callable[[Mapping[str, Any], str], RowInfo]
    assign_ids: Callable[[Sequence[RowInfo]], dict[tuple[str, str], str]]
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def image_prefix(self) -> str:
        """Key prefix of the dataset's objects in the image store."""
        return image_prefix(self.dataset)


def add_build_arguments(parser: argparse.ArgumentParser, source: DenseSource) -> None:
    """Add ``--revision``, the required taxonomy pin and ``--cache-dir`` every dense ingest shares."""
    parser.add_argument(
        "--revision",
        default=source.revision,
        help="Hugging Face revision to stage (default: %(default)s)",
    )
    pin_flags(parser, "taxonomy-", "the mermaid-benthic taxonomy")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache for the taxonomy and the fetched pool parts and registry; the stage "
        "dir is read first (default: %(default)s)",
    )


def _list_repo_files(repo: str, revision: str) -> list[str]:
    return HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)


def select_shards(files: Sequence[str], pattern: re.Pattern[str]) -> list[tuple[str, str]]:
    """Return ``(file, split)`` for each file the pattern matches, sorted by file name."""
    found = [(f, m.group(1)) for f in files if (m := pattern.fullmatch(f))]
    return sorted(found)


def _shards_or_raise(files: Sequence[str], source: DenseSource) -> list[tuple[str, str]]:
    """Return the shards to stage, requiring at least one and no stray parquet in the shard dir.

    Raises:
        ValueError: No file matches the pattern, or a parquet under ``source.shard_dir`` does not.
    """
    shards = select_shards(files, source.shard_pattern)
    if not shards:
        raise ValueError(f"no shard of {source.repo} matches {source.shard_pattern.pattern}")
    matched = {name for name, _ in shards}
    for name in sorted(files):
        if name.startswith(source.shard_dir) and name.endswith(".parquet") and name not in matched:
            raise ValueError(
                f"{name} is under {source.shard_dir} but does not match the shard pattern"
            )
    return shards


def read_header(image: bytes, mask: bytes) -> ImageHeader | None:
    """Return the header of the image, or None if it or the mask is unreadable.

    The image must be JPEG or PNG with a readable size and the mask must be PNG.
    """
    media_type = sniff_media_type(image)
    if media_type is None or sniff_media_type(mask) != _PNG:
        return None
    dims = image_size(image)
    return None if dims is None else ImageHeader(media_type, dims[0], dims[1])


class MaskInvalid(ValueError):
    """A mask cannot serve as a label map for its image."""


def label_pixel_counts(
    mask: bytes, size: tuple[int, int], vocab_ids: Collection[int]
) -> dict[int, int]:
    """Count mask pixels per native label, excluding 0; the check both dense builds share.

    The mask must match ``size`` (width, height), have a mode whose pixel values are label ids, and
    hold only ids in ``vocab_ids`` or 0.

    Raises:
        MaskInvalid: The mask is undecodable, mis-sized, not single-channel, or holds another id.
    """
    try:
        decoded = Image.open(io.BytesIO(mask))
        if decoded.size != size:
            raise MaskInvalid(
                f"mask size {decoded.size[0]}x{decoded.size[1]} differs from image size "
                f"{size[0]}x{size[1]}"
            )
        if decoded.mode not in _ID_MODES:
            raise MaskInvalid(f"mask mode {decoded.mode} does not hold label ids")
        values, counts = np.unique(np.asarray(decoded), return_counts=True)
    except OSError as exc:
        raise MaskInvalid(f"mask cannot be decoded: {exc}") from exc
    stray = sorted({int(v) for v in values} - set(vocab_ids) - {0})
    if stray:
        raise MaskInvalid(f"mask holds ids outside the vocabulary: {stray[:5]}")
    return {int(v): int(n) for v, n in zip(values, counts, strict=True) if v != 0}


def _object_fields(data: bytes) -> tuple[str, int, str]:
    return md5_hex(data), len(data), crc64nvme_b64(data)


def image_row(
    image_id: str,
    info: RowInfo,
    image: bytes,
    mask: bytes,
    header: ImageHeader,
) -> dict[str, Any]:
    """Build the ``images.parquet`` row; keys are relative to the dataset's image prefix."""
    etag, size, crc = _object_fields(image)
    mask_etag, mask_size, mask_crc = _object_fields(mask)
    return {
        "image_id": image_id,
        "key": f"{info.group}/{info.stem}.{EXTENSIONS[header.media_type]}",
        "etag": etag,
        "size": size,
        "crc64nvme": crc,
        "media_type": header.media_type,
        "width": header.width,
        "height": header.height,
        "group": info.group,
        "mask_key": f"{info.group}/{info.stem}{MASK_SUFFIX}",
        "mask_etag": mask_etag,
        "mask_size": mask_size,
        "mask_crc64nvme": mask_crc,
        "source_fingerprint": hashlib.sha256(image).hexdigest(),
        "source_name": info.source_name,
        "attrs": json.dumps(info.attrs, sort_keys=True),
    }


def _batches(path: str, columns: Sequence[str]) -> Iterator[list[dict[str, Any]]]:
    with pq.ParquetFile(path) as parquet:
        for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=list(columns)):
            yield batch.to_pylist()


def read_infos(
    source: DenseSource, shards: Sequence[tuple[str, str]], revision: str
) -> list[RowInfo]:
    """Describe every row from the metadata columns alone, without reading image bytes."""
    infos: list[RowInfo] = []
    for name, split in shards:
        local = hf_hub_download(source.repo, name, repo_type="dataset", revision=revision)
        for rows in _batches(local, source.meta_columns):
            infos.extend(source.describe(row, split) for row in rows)
    return infos


def _bytes_of(cell: Mapping[str, Any] | None) -> bytes:
    return (cell or {}).get("bytes") or b""


def _resolve_target(target: str | None, index: TaxonomyNameIndex) -> tuple[str | None, str | None]:
    """Return the taxonomy ``(id, canonical name)`` of ``target``, or ``(None, target)`` if absent."""
    match = resolve_taxonomy_name(target, index) if target is not None else None
    return match if match else (None, target)


def labels_table(vocab: Mapping[int, str], curated: pa.Table, attributes: pa.Table) -> pa.Table:
    """Join the vocabulary to the curated map on ``label_id`` and resolve targets in the taxonomy.

    A target found in ``attributes``, ignoring case, takes its canonical name and id; one not found
    keeps the curated value with a null id.

    Raises:
        ValueError: A curated row names a label the vocabulary does not, or spells it differently.
        AmbiguousTaxonomyName: A curated target matches more than one taxonomy name, ignoring case.
    """
    curated_rows = {r["label_id"]: r for r in curated.to_pylist()}
    for label_id, row in curated_rows.items():
        if vocab.get(label_id) != row["name"]:
            raise ValueError(
                f"curated label {label_id} is named {row['name']!r}; "
                f"the vocabulary has {vocab.get(label_id)!r}"
            )
    index = taxonomy_name_index(attributes)
    ids = sorted(vocab)
    resolved = [
        _resolve_target(
            curated_rows[i]["mermaid_benthic_attribute"] if i in curated_rows else None, index
        )
        for i in ids
    ]
    return pa.table(
        {
            "label_id": ids,
            "name": [vocab[i] for i in ids],
            "mermaid_benthic_attribute_id": [attr_id for attr_id, _ in resolved],
            "mermaid_benthic_attribute": [name for _, name in resolved],
            "mermaid_growth_form": [None] * len(ids),
            "mapping_source": ["curated"] * len(ids),
        },
        schema=LABELS_SCHEMA,
    )


def label_counts_table(counts: Sequence[tuple[str, int, int]]) -> pa.Table:
    """Build ``stats/label_counts.parquet`` from ``(image_id, label_id, n)`` triples."""
    return pa.table(
        {
            "image_id": [c[0] for c in counts],
            "label_id": [c[1] for c in counts],
            "n": [c[2] for c in counts],
        },
        schema=LABEL_COUNTS_SCHEMA,
    )


def _command_line(source: DenseSource, args: argparse.Namespace) -> str:
    parts = [
        "segdata",
        "pool",
        "ingest",
        source.dataset,
        "--stage-dir",
        str(args.stage_dir),
        "--revision",
        args.revision,
        *pin_command_parts(args, "taxonomy-"),
    ]
    return shlex.join(parts)


@dataclass
class _Staged:
    rows: list[dict[str, Any]] = field(default_factory=list)
    counts: list[tuple[str, int, int]] = field(default_factory=list)
    files: list[StagedFile] = field(default_factory=list)
    unreadable: Counter[str] = field(default_factory=Counter)
    mask_invalid: Counter[str] = field(default_factory=Counter)

    def dropped_by_group(self) -> dict[str, dict[str, int]]:
        """Return each group seen in the shards with its dropped counts, 0 when none were dropped."""
        groups = sorted(
            {row["group"] for row in self.rows} | {*self.unreadable, *self.mask_invalid}
        )
        return {
            group: {
                "image_unreadable_header": self.unreadable[group],
                "mask_invalid": self.mask_invalid[group],
            }
            for group in groups
        }


def _suffixed_image_key(row: Mapping[str, Any], suffix: str) -> str:
    extension = PurePosixPath(row["key"]).suffix
    return f"{row['key'].removesuffix(extension)}~{suffix}{extension}"


def _suffixed_mask_key(row: Mapping[str, Any], suffix: str) -> str:
    return f"{row['mask_key'].removesuffix(MASK_SUFFIX)}~{suffix}{MASK_SUFFIX}"


@dataclass
class _PoolKeyer:
    """Keys each row's image and mask through its group's pool index, built once per group.

    ``stems`` are the image store's keys under ``prefix``, less extension and CRC suffix.
    """

    client: Any
    stage_dir: Path
    cache_dir: Path
    family: str
    prefix: str
    stems: frozenset[str]
    indexes: dict[str, PoolIndex] = field(default_factory=dict)

    def key(self, record: dict[str, Any]) -> tuple[dict[str, Any], set[str]]:
        """Return ``record`` with its pool image and mask keys, and those of them already pooled."""
        group = record["group"]
        if group not in self.indexes:
            self.indexes[group] = group_index(
                self.client, self.stage_dir, self.cache_dir, self.family, group
            )
        index = self.indexes[group]
        (image_key,), pooled = pool_keys(
            self.client,
            [record],
            index.objects,
            index.published_keys,
            self.stems,
            self.prefix,
            _suffixed_image_key,
            IMAGE_COLUMNS,
        )
        (mask_key,), mask_pooled = pool_keys(
            self.client,
            [record],
            index.masks,
            index.published_keys,
            self.stems,
            self.prefix,
            _suffixed_mask_key,
            MASK_COLUMNS,
        )
        return {**record, "key": image_key, "mask_key": mask_key}, pooled | mask_pooled


def _stage_record(
    keyer: _PoolKeyer, record: dict[str, Any], image: bytes, mask: bytes, out: _Staged
) -> None:
    """Key ``record`` through the pool, then stage and plan its image and mask unless pooled."""
    keyed, pooled = keyer.key(record)
    for key, size, crc, data, content_type in (
        (keyed["key"], keyed["size"], keyed["crc64nvme"], image, keyed["media_type"]),
        (keyed["mask_key"], keyed["mask_size"], keyed["mask_crc64nvme"], mask, _PNG),
    ):
        if key not in pooled:
            stage_bytes(keyer.stage_dir, keyer.prefix + key, data)
            out.files.append(StagedFile(keyer.prefix + key, size, crc, content_type))
    out.rows.append(keyed)


def _stage_shard(
    source: DenseSource,
    keyer: _PoolKeyer,
    local: str,
    split: str,
    ids: Mapping[tuple[str, str], str],
    vocab_ids: Collection[int],
    out: _Staged,
) -> None:
    columns = (*source.meta_columns, "image", "label")
    for rows in _batches(local, columns):
        for row in rows:
            info = source.describe(row, split)
            image_id = ids[(info.group, info.stem)]
            image, mask = _bytes_of(row["image"]), _bytes_of(row["label"])
            header = read_header(image, mask)
            if header is None:
                logger.warning("dropping image %s: unreadable image or mask header", image_id)
                out.unreadable[info.group] += 1
                continue
            try:
                label_counts = label_pixel_counts(mask, (header.width, header.height), vocab_ids)
            except MaskInvalid as exc:
                logger.warning("dropping image %s: invalid mask: %s", image_id, exc)
                out.mask_invalid[info.group] += 1
                continue
            _stage_record(keyer, image_row(image_id, info, image, mask, header), image, mask, out)
            out.counts.extend((image_id, label, n) for label, n in sorted(label_counts.items()))


def run_ingest(source: DenseSource, args: argparse.Namespace, client: Any) -> int:
    """Stage a dense pool part per group of ``args.revision`` and the label registry.

    ``client`` is the real S3 client; it is only read, to check and sync the pinned taxonomy, to
    find the family's published parts and registry to reuse or extend, and to list and HEAD the
    family's image store.

    Returns:
        0 when every group's part is staged or reused, 1 when some group lost every image.

    Raises:
        FileNotFoundError: No repo root holding ``uv.lock`` is found.
        ValueError: No shard matches, a stray parquet sits in the shard directory, image ids
            collide, the curated map disagrees with the vocabulary, or two groups differ only by
            case.
        AmbiguousTaxonomyName: A curated target matches two taxonomy names that differ only in case.
        ObjectConflict: A staged file exists with other bytes.
        PublishRefused: The git tree is dirty or unpushed, or the pinned taxonomy is not published.
        SchemaValidationError: The labels do not extend the family's newest label registry.
    """
    repo = publishable_repo(Path(__file__).resolve().parent)
    pin = taxonomy_pin_from_args(args)
    taxonomy = load_taxonomy(client, DATASET_BUCKET, pin, cache_dir=args.cache_dir)
    shards = _shards_or_raise(_list_repo_files(source.repo, args.revision), source)
    vocab_path = hf_hub_download(
        source.repo, source.vocab_file, repo_type="dataset", revision=args.revision
    )
    vocab = source.parse_vocab(Path(vocab_path).read_bytes())
    labels = labels_table(
        vocab,
        load_curated(source.dataset, key="label_id", root=CURATED_ROOT),
        taxonomy.benthic_attributes,
    )
    ids = source.assign_ids(read_infos(source, shards, args.revision))
    out = _Staged()
    keyer = _PoolKeyer(
        client,
        args.stage_dir,
        args.cache_dir,
        source.dataset,
        source.image_prefix,
        stored_ids(client, source.image_prefix),
    )
    for name, split in shards:
        local = hf_hub_download(source.repo, name, repo_type="dataset", revision=args.revision)
        _stage_shard(source, keyer, local, split, ids, vocab.keys(), out)
    mapping_file = curated_source(source.dataset, root=CURATED_ROOT)
    staged = stage_ingest(
        client,
        args.stage_dir,
        args.cache_dir,
        family=source.dataset,
        kind="dense",
        groups=split_by_group(
            pa.Table.from_pylist(out.rows, schema=IMAGES_SCHEMA),
            label_counts=label_counts_table(out.counts),
            dropped_by_group=out.dropped_by_group(),
            uploads=out.files,
        ),
        labels=labels,
        label_mapping=label_mapping_record(
            labels, sha256=mapping_file.sha256, path=mapping_file.path, git_sha=repo.git.sha
        ),
        taxonomy=pin,
        image_store=ImageStore(bucket=DATASET_BUCKET, prefix=source.image_prefix, owner="segdata"),
        source=SourceInfo(
            type="huggingface",
            uri=f"hf://datasets/{source.repo}",
            revision=args.revision,
            citation=source.citation,
            license=source.license,
        ),
        command=_command_line(source, args),
        repo=repo,
    )
    for group, counts in staged.emptied.items():
        logger.error("group %s: every image was dropped, no part staged: %s", group, counts)
    return 1 if staged.emptied else 0


def stem_of(filename: str) -> str:
    """Return the file name without its directory or extension."""
    return PurePosixPath(filename).stem
