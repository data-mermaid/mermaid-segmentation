"""Shared reading of dense datasets from a pinned Hugging Face revision.

Shards are streamed in small batches; each readable image and its mask is written to the stage
unchanged and listed as a ``StagedFile`` for upload, with its ``images.parquet`` row and its mask
pixel counts.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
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

from segdata_etl.common import versions
from segdata_etl.common.copy_plan import ImageHeader, StagedFile, stage_bytes
from segdata_etl.common.labels import (
    label_mapping_record,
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
from segdata_etl.common.stage import stage_version
from segdata_etl.common.store_keys import stored_ids
from segdata_etl.datasets import external
from segdata_etl.label_maps.curated import curated_source, load_curated
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import probe_repo
from segdata_spec.layout import image_prefix
from segdata_spec.manifest import SourceInfo
from segdata_spec.s3 import crc64nvme_b64
from segdata_spec.schema import IMAGES_SCHEMA, LABEL_COUNTS_SCHEMA, LABELS_SCHEMA, DatasetTables

logger = logging.getLogger(__name__)

BATCH_SIZE = 16
MASK_SUFFIX = "_label.png"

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

    @property
    def image_prefix(self) -> str:
        """Key prefix of the dataset's objects in the image store."""
        return image_prefix(self.dataset)


def _list_repo_files(repo: str, revision: str) -> list[str]:
    return HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)


def _shards_or_raise(files: Sequence[str], source: DenseSource) -> list[tuple[str, str]]:
    """Return the shards to stage, requiring at least one and no stray parquet in the shard dir.

    Raises:
        ValueError: No file matches the pattern, or a parquet under ``source.shard_dir`` does not.
    """
    shards = sorted((f, m.group(1)) for f in files if (m := source.shard_pattern.fullmatch(f)))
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


def labels_table(vocab: Mapping[int, str], curated: pa.Table, attributes: pa.Table) -> pa.Table:
    """Join the vocabulary to the curated map on ``label_id`` and resolve targets in the taxonomy.

    A target found in ``attributes``, ignoring case, takes its canonical name and id; one not found
    keeps the curated value with a null id.

    Raises:
        ValueError: A curated row names a label the vocabulary does not, or spells it differently,
            or a vocabulary label has no curated row.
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
    absent = [i for i in ids if i not in curated_rows]
    if absent:
        raise ValueError(f"the curated map has no row for vocabulary label ids {absent}")
    targets = [curated_rows[i]["mermaid_benthic_attribute"] for i in ids]
    resolved = [
        (resolve_taxonomy_name(t, index) if t is not None else None) or (None, t) for t in targets
    ]
    return pa.table(
        {
            "label_id": ids,
            "name": [vocab[i] for i in ids],
            "mermaid_benthic_attribute_id": [attr_id for attr_id, _ in resolved],
            "mermaid_benthic_attribute": [name for _, name in resolved],
            "mermaid_growth_form": [None] * len(ids),
            "mermaid_growth_form_id": [None if attr_id is None else "" for attr_id, _ in resolved],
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


@dataclass(frozen=True)
class _Store:
    """Where records are staged and the image store's key stems, listed once."""

    client: Any
    stage_dir: Path
    prefix: str
    stored: frozenset[str]
    workers: int


def _stage_records(
    store: _Store, records: Sequence[tuple[dict[str, Any], bytes, bytes]], out: _Staged
) -> None:
    """Key ``records`` against the image store at once, then stage and plan what the store lacks.

    Each record is ``(row, image bytes, mask bytes)``. An image or mask whose unsuffixed key the
    store holds with the same bytes is neither staged nor uploaded.
    """
    keyed_rows, image_matches, mask_matches = external.store_keyed_rows(
        store.client,
        store.prefix,
        store.stored,
        [row for row, _, _ in records],
        workers=store.workers,
        suffix_image=_suffixed_image_key,
        suffix_mask=_suffixed_mask_key,
    )
    for keyed, (_, image, mask) in zip(keyed_rows, records, strict=True):
        image_id = keyed["image_id"]
        for key, size, crc, data, content_type, present in (
            (keyed["key"], keyed["size"], keyed["crc64nvme"], image, keyed["media_type"], image_id in image_matches),
            (keyed["mask_key"], keyed["mask_size"], keyed["mask_crc64nvme"], mask, _PNG, image_id in mask_matches),
        ):  # fmt: skip
            if not present:
                stage_bytes(store.stage_dir, store.prefix + key, data)
                out.files.append(StagedFile(store.prefix + key, size, crc, content_type))
        out.rows.append(keyed)


def _stage_shard(
    source: DenseSource,
    store: _Store,
    local: str,
    split: str,
    ids: Mapping[tuple[str, str], str],
    vocab_ids: Collection[int],
    out: _Staged,
) -> None:
    columns = (*source.meta_columns, "image", "label")
    for rows in _batches(local, columns):
        records: list[tuple[dict[str, Any], bytes, bytes]] = []
        for row in rows:
            info = source.describe(row, split)
            image_id = ids[(info.group, info.stem)]
            image, mask = row["image"]["bytes"], row["label"]["bytes"]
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
            records.append((image_row(image_id, info, image, mask, header), image, mask))
            out.counts.extend((image_id, label, n) for label, n in sorted(label_counts.items()))
        _stage_records(store, records, out)


def build_dense(source: DenseSource, args: argparse.Namespace, client: Any) -> int:
    """Stage one version of the pinned revision of ``source`` under ``args.stage_dir``.

    Image and mask bytes are staged and planned as uploads, except those the image store holds
    at the unsuffixed key with the same bytes. Changed bytes get a ``~<crc8>`` key.

    Returns:
        0 once the version is staged.

    Raises:
        FileNotFoundError: No repo root holding ``uv.lock`` is found.
        PublishRefused: The pinned taxonomy is not published.
        ValueError: No shard matches, a stray parquet sits in the shard directory, image ids
            collide, or the curated map disagrees with the vocabulary.
        AmbiguousTaxonomyName: A curated target matches two taxonomy names that differ only in case.
        ObjectConflict: A staged file exists with other bytes.
        SchemaValidationError: A table fails its schema or the cross-table rules.
    """
    repo = probe_repo(Path(__file__).resolve().parent)
    taxonomy = external.load_pinned_taxonomy(args, client)
    shards = _shards_or_raise(_list_repo_files(source.repo, source.revision), source)
    vocab_path = hf_hub_download(
        source.repo, source.vocab_file, repo_type="dataset", revision=source.revision
    )
    vocab = source.parse_vocab(Path(vocab_path).read_bytes())
    labels = labels_table(
        vocab, load_curated(source.dataset, key="label_id"), taxonomy.benthic_attributes
    )
    ids = source.assign_ids(read_infos(source, shards, source.revision))
    out = _Staged()
    store = _Store(
        client,
        args.stage_dir,
        source.image_prefix,
        stored_ids(client, source.image_prefix),
        args.workers,
    )
    for name, split in shards:
        local = hf_hub_download(source.repo, name, repo_type="dataset", revision=source.revision)
        _stage_shard(source, store, local, split, ids, vocab.keys(), out)
    mapping_file = curated_source(source.dataset)
    stage_version(
        args.stage_dir,
        repo=repo,
        client=client,
        dataset=source.dataset,
        kind="dense",
        tables=DatasetTables(
            images=pa.Table.from_pylist(out.rows, schema=IMAGES_SCHEMA),
            labels=labels,
            label_counts=label_counts_table(out.counts),
            points=None,
        ),
        image_store=versions.image_store(DATASET_BUCKET, source.dataset),
        etl_command=external.build_command(source.dataset, args),
        source=SourceInfo(
            type="huggingface",
            uri=f"hf://datasets/{source.repo}",
            revision=source.revision,
            citation=source.citation,
            license=source.license,
        ),
        label_mapping=label_mapping_record(
            labels, sha256=mapping_file.sha256, path=mapping_file.path, git_sha=repo.git.sha
        ),
        dropped=external.version_drops({}, out.dropped_by_group()),
        taxonomy=taxonomy_pin_from_args(args),
        uploads=out.files,
    )
    return 0
