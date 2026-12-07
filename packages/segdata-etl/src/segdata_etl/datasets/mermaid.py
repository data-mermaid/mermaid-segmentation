"""``segdata pool ingest mermaid``: stage a pool part and the label registry from MERMAID's confirmed annotations.

The ingest reads the nightly annotations parquet and the source image headers, never writes to S3,
and leaves under ``--stage-dir`` one part of group ``mermaid`` in the ``mermaid`` pool family, with
the ``copies.jsonl`` a later promote step runs to copy the images into the dataset bucket, and the
label registry. An image whose source ETag matches its row in the group's pool index reuses that row with no read. Bytes equal to the pooled or stored object keep its key; other bytes
get a key suffixed with their CRC64NVME, so a published object is never replaced. Feature vectors
attach later, with ``segdata features attach``, once a version is promoted.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import shlex
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import ClientError

from segdata_etl.common.cli_flags import pin_command_parts, pin_flags
from segdata_etl.common.copy_plan import (
    ImageHeader,
    ImageOutcome,
    ObjectFacts,
    copy_plan,
)
from segdata_etl.common.copy_plan import probe_image as probe_source_image
from segdata_etl.common.labels import load_taxonomy, taxonomy_pin_from_args
from segdata_etl.common.s3_objects import EXTENSIONS, split_s3_uri
from segdata_etl.common.stage import DEFAULT_CACHE_DIR
from segdata_etl.common.versions import bare_fingerprints
from segdata_etl.pool.families import RENAMABLE_COLUMNS
from segdata_etl.pool.index import (
    PoolIndex,
    group_index,
    pool_keys,
    previous_labels,
    stored_ids,
)
from segdata_etl.pool.ingest import split_by_group, stage_ingest
from segdata_etl.pool.stage import newest_registry
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import publishable_repo
from segdata_spec.layout import image_prefix
from segdata_spec.manifest import ImageStore, LabelMapping, SourceInfo
from segdata_spec.read import Taxonomy
from segdata_spec.s3 import is_not_found, is_precondition_failed, norm_etag
from segdata_spec.schema import IMAGES_SCHEMA, LABELS_SCHEMA, POINTS_SCHEMA

logger = logging.getLogger(__name__)

FAMILY = "mermaid"
SOURCE_BUCKET = "coral-reef-training"
SOURCE_IMAGE_PREFIX = "mermaid/"
DEFAULT_ANNOTATIONS_URI = f"s3://{SOURCE_BUCKET}/mermaid/mermaid_confirmed_annotations.parquet"
IMAGE_PREFIX = image_prefix(FAMILY)
IMAGE_STORE = ImageStore(bucket=DATASET_BUCKET, prefix=IMAGE_PREFIX, owner="segdata")
GROUP = "mermaid"
ANNOTATOR = "default"
DEFAULT_WORKERS = 16


class AnnotationsChanged(Exception):
    """The annotations parquet was rewritten between the HEAD and the GET of one ingest."""


@dataclass(frozen=True)
class AnnotationsFile:
    """The annotations table and the object version it was read from."""

    table: pd.DataFrame
    etag: str
    last_modified: str


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the ``segdata pool ingest mermaid`` flags."""
    parser.add_argument("--annotations-uri", default=DEFAULT_ANNOTATIONS_URI)
    parser.add_argument(
        "--annotation-date-cutoff",
        required=True,
        help="YYYY-MM-DD; keep annotations updated through the end of this day (UTC), inclusive",
    )
    pin_flags(parser, "taxonomy-", "the mermaid-benthic taxonomy")
    parser.add_argument(
        "--stage-dir", type=Path, required=True, help="Local directory the part is staged in"
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Local cache for the taxonomy and the fetched pool part and registry; the stage dir "
        "is read first (default: %(default)s)",
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument("-v", "--verbose", action="store_true")


def read_annotations(client: Any, uri: str) -> AnnotationsFile:
    """HEAD the parquet, then GET exactly that version.

    Raises:
        AnnotationsChanged: The object was replaced between the HEAD and the GET.
    """
    bucket, key = split_s3_uri(uri)
    head = client.head_object(Bucket=bucket, Key=key)
    etag = head["ETag"]
    try:
        body = client.get_object(Bucket=bucket, Key=key, IfMatch=etag)["Body"].read()
    except ClientError as exc:
        if is_precondition_failed(exc):
            raise AnnotationsChanged(
                f"{uri} changed while it was being read; rerun the ingest"
            ) from exc
        raise
    frame = pq.read_table(io.BytesIO(body)).to_pandas()
    return AnnotationsFile(frame, norm_etag(etag), head["LastModified"].isoformat())


def apply_cutoff(annotations: pd.DataFrame, cutoff: str) -> tuple[pd.DataFrame, int]:
    """Keep rows updated through the end of the ``cutoff`` day (UTC), inclusive; return them and the drop count."""
    keep = annotations["updated_on"] < pd.Timestamp(cutoff, tz="UTC") + pd.Timedelta(days=1)
    return annotations[keep], int((~keep).sum())


def _image_row(
    image_id: str,
    source_key: str,
    facts: ObjectFacts,
    header: ImageHeader,
    region: tuple[Any, Any],
) -> dict[str, Any]:
    return {
        "image_id": image_id,
        "key": f"{image_id}.{EXTENSIONS[header.media_type]}",
        "etag": facts.etag,
        "size": facts.size,
        "crc64nvme": facts.crc64nvme,
        "media_type": header.media_type,
        "width": header.width,
        "height": header.height,
        "group": GROUP,
        "mask_key": None,
        "mask_etag": None,
        "mask_size": None,
        "mask_crc64nvme": None,
        "source_fingerprint": facts.source_etag,
        "source_name": None,
        "attrs": json.dumps(
            {"source_key": source_key, "region_id": region[0], "region_name": region[1]},
            sort_keys=True,
        ),
    }


def _source_key(row: Mapping[str, Any]) -> str:
    source_key: str = json.loads(row["attrs"])["source_key"]
    return source_key


def _head_source(client: Any, image_id: str) -> tuple[str, Mapping[str, Any]] | None:
    """HEAD ``mermaid/<id>.png``, then ``.jpg``; return the key found and its HEAD, or None."""
    for extension in (".png", ".jpg"):
        key = f"{SOURCE_IMAGE_PREFIX}{image_id}{extension}"
        try:
            head: Mapping[str, Any] = client.head_object(
                Bucket=SOURCE_BUCKET, Key=key, ChecksumMode="ENABLED"
            )
        except ClientError as exc:
            if is_not_found(exc):
                continue
            raise
        return key, head
    return None


def probe_image(
    client: Any,
    image_id: str,
    region: tuple[Any, Any],
    pool_rows: Mapping[str, dict[str, Any]],
) -> ImageOutcome:
    """Decide one image from its source HEAD and, unless a pool row matches, its bytes."""
    found = _head_source(client, image_id)
    if found is None:
        return ImageOutcome(image_id, dropped="image_deleted_at_source")
    source_key, head = found
    return probe_source_image(
        client,
        SOURCE_BUCKET,
        image_id,
        source_key,
        head,
        pool_rows,
        lambda facts, header: _image_row(image_id, source_key, facts, header, region),
        found_as_jpg=source_key.endswith(".jpg"),
    )


def first_regions(annotations: pd.DataFrame) -> dict[str, tuple[Any, Any]]:
    """Map each image to the region of its first point by ``point_id``."""
    first = annotations.sort_values(["image_id", "point_id"]).drop_duplicates("image_id")
    return {
        str(row.image_id): (row.region_id, row.region_name) for row in first.itertuples(index=False)
    }


def _gf_id(frame: pd.DataFrame) -> pd.Series:
    return frame["growth_form_id"].fillna("")


def growth_form_ids(taxonomy: Taxonomy) -> dict[str, str]:
    """Map each growth form name of ``taxonomy`` to its id."""
    forms = taxonomy.growth_forms
    return dict(zip(forms.column("name").to_pylist(), forms.column("id").to_pylist(), strict=True))


def earlier_label_ids(
    earlier_labels: pa.Table, form_ids: Mapping[str, str]
) -> dict[tuple[str, str], int]:
    """Map the earlier registry's ``(benthic_attribute_id, growth_form_id or '')`` to its ``label_id``.

    The registry records growth form names; ``form_ids`` resolves them to ids, so a growth form
    renamed since keeps its label.

    Raises:
        ValueError: A growth form name of ``earlier_labels`` is not in ``form_ids``.
    """
    rows = earlier_labels.to_pylist()
    unknown = sorted(
        {r["mermaid_growth_form"] for r in rows if r["mermaid_growth_form"]} - set(form_ids)
    )
    if unknown:
        raise ValueError(f"the earlier registry names growth forms the taxonomy lacks: {unknown}")
    return {
        (
            row["mermaid_benthic_attribute_id"],
            form_ids[row["mermaid_growth_form"]] if row["mermaid_growth_form"] else "",
        ): row["label_id"]
        for row in rows
    }


def _assign_label_ids(pairs: pd.DataFrame, known: Mapping[tuple[str, str], int]) -> list[int]:
    """Reuse the earlier id for each matching pair; number the rest upward from its maximum."""
    next_id = max(known.values(), default=0) + 1
    ids = []
    for ba_id, gf_id in zip(pairs["benthic_attribute_id"], pairs["_gf"], strict=True):
        label_id = known.get((ba_id, gf_id))
        if label_id is None:
            label_id, next_id = next_id, next_id + 1
        ids.append(label_id)
    return ids


def with_label_ids(
    annotations: pd.DataFrame, known: Mapping[tuple[str, str], int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Give each BA+GF pair a ``label_id``, in ``(benthic_attribute_id, growth_form_id or '')`` order.

    A pair in ``known`` (from ``earlier_label_ids``) keeps its id; the other pairs are numbered
    upward from the largest known id, from 1 when ``known`` is empty.

    Returns the annotations with a ``label_id`` column and the labels frame.
    """
    frame = annotations.assign(_gf=_gf_id(annotations))
    pairs = (
        frame[["benthic_attribute_id", "_gf", "benthic_attribute_name", "growth_form_name"]]
        .drop_duplicates(["benthic_attribute_id", "_gf"])
        .sort_values(["benthic_attribute_id", "_gf"])
        .reset_index(drop=True)
    )
    pairs["label_id"] = _assign_label_ids(pairs, known)
    ids = pairs.set_index(["benthic_attribute_id", "_gf"])["label_id"]
    keyed = frame.set_index(["benthic_attribute_id", "_gf"]).index
    labelled = annotations.assign(label_id=ids.reindex(keyed).to_numpy())
    return labelled, pairs


def _pair_rows(pairs: pd.DataFrame) -> list[dict[str, Any]]:
    """Return the registry row of each numbered pair; the name keeps a trailing ``::`` with no growth form."""
    gf_names = (
        pairs["growth_form_name"].astype(object).where(pairs["growth_form_name"].notna(), None)
    )
    return [
        {
            "label_id": int(label_id),
            "name": f"{ba_name}::{gf or ''}",
            "mermaid_benthic_attribute_id": ba_id,
            "mermaid_benthic_attribute": ba_name,
            "mermaid_growth_form": gf or "",
            "mapping_source": "identity",
        }
        for label_id, ba_id, ba_name, gf in zip(
            pairs["label_id"],
            pairs["benthic_attribute_id"],
            pairs["benthic_attribute_name"],
            gf_names,
            strict=True,
        )
    ]


def _require_taxonomy_ids(pairs: pd.DataFrame, taxonomy: Taxonomy) -> None:
    """Refuse pairs whose benthic attribute or growth form id the taxonomy lacks, naming the ids.

    Raises:
        ValueError: A ``benthic_attribute_id`` is not a taxonomy benthic attribute, or a non-empty
            growth form id is not a taxonomy growth form.
    """
    attributes = set(taxonomy.benthic_attributes.column("id").to_pylist())
    unknown = sorted(set(pairs["benthic_attribute_id"]) - attributes)
    if unknown:
        raise ValueError(f"labels name benthic attribute ids the taxonomy lacks: {unknown}")
    growth_forms = set(taxonomy.growth_forms.column("id").to_pylist())
    unknown = sorted({gf for gf in pairs["_gf"] if gf} - growth_forms)
    if unknown:
        raise ValueError(f"labels name growth form ids the taxonomy lacks: {unknown}")


def registry_labels(prev: pa.Table | None, pairs: pd.DataFrame) -> pa.Table:
    """Return ``prev`` with the pairs' names over its ids and the pairs' new ids, in id order.

    Every row of ``prev`` is kept; a pair it holds refreshes the ``RENAMABLE_COLUMNS``. None
    starts from no row.
    """
    built = {row["label_id"]: row for row in _pair_rows(pairs)}
    rows = [
        {**row, **{c: built[row["label_id"]][c] for c in RENAMABLE_COLUMNS}}
        if row["label_id"] in built
        else row
        for row in ([] if prev is None else prev.to_pylist())
    ]
    held = {row["label_id"] for row in rows}
    rows += [row for label_id, row in built.items() if label_id not in held]
    return pa.Table.from_pylist(sorted(rows, key=lambda row: row["label_id"]), schema=LABELS_SCHEMA)


def registry_sha256(registry: pa.Table) -> str:
    """Hash the registry as compact JSON of ``[label_id, ba_id, growth_form]`` rows, by label_id."""
    entries = sorted(
        [row["label_id"], row["mermaid_benthic_attribute_id"], row["mermaid_growth_form"]]
        for row in registry.to_pylist()
    )
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def points_table(labelled: pd.DataFrame) -> pa.Table:
    """Build ``points.parquet`` rows from annotations carrying ``label_id``."""
    return pa.table(
        {
            "image_id": labelled["image_id"].astype(str).tolist(),
            "row": labelled["row"].tolist(),
            "col": labelled["col"].tolist(),
            "label_id": labelled["label_id"].tolist(),
            "annotator": [ANNOTATOR] * len(labelled),
        },
        schema=POINTS_SCHEMA,
    )


def _suffixed_key(row: Mapping[str, Any], suffix: str) -> str:
    return f"{row['image_id']}~{suffix}.{EXTENSIONS[row['media_type']]}"


def _key_probed(
    client: Any, rows: Sequence[dict[str, Any]], index: PoolIndex, stems: frozenset[str]
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Key the probed rows through the pool; return them and the keys already pooled.

    A key is pooled when a published part of the group names it or the image store holds the
    probed bytes there.
    """
    keys, pooled = pool_keys(
        client, rows, index.objects, index.published_keys, stems, IMAGE_PREFIX, _suffixed_key
    )
    keyed = [{**row, "key": key} for row, key in zip(rows, keys, strict=True)]
    return keyed, frozenset(index.published_keys | pooled)


def _part_rows(
    client: Any, outcomes: Sequence[ImageOutcome], index: PoolIndex
) -> tuple[pa.Table, list[dict[str, Any]]]:
    """Return the part's images, reused rows verbatim, and the copies of the keys not yet pooled.

    A reused row is the pool row as stored, quoted source fingerprint included, so an unchanged
    part keeps its content.
    """
    verbatim = {row["image_id"]: row for row in index.images.to_pylist()}
    reused = [verbatim[o.image_id] for o in outcomes if o.row is not None and o.reused]
    probed = [o.row for o in outcomes if o.row is not None and not o.reused]
    keyed, pooled = _key_probed(client, probed, index, stored_ids(client, IMAGE_PREFIX))
    rows = sorted([*reused, *keyed], key=lambda row: row["image_id"])
    copies = copy_plan(
        [row for row in rows if row["key"] not in pooled],
        src_bucket=SOURCE_BUCKET,
        src_key=_source_key,
        dst_prefix=IMAGE_PREFIX,
    )
    return pa.Table.from_pylist(rows, schema=IMAGES_SCHEMA), copies


def _command_line(args: argparse.Namespace) -> str:
    parts = ["segdata", "pool", "ingest", "mermaid", "--stage-dir", str(args.stage_dir)]
    parts += ["--annotations-uri", str(args.annotations_uri)]
    parts += ["--annotation-date-cutoff", str(args.annotation_date_cutoff)]
    parts += pin_command_parts(args, "taxonomy-")
    return shlex.join(parts)


def _probe_all(
    client: Any,
    regions: Mapping[str, tuple[Any, Any]],
    pool_rows: Mapping[str, dict[str, Any]],
    workers: int,
) -> list[ImageOutcome]:
    image_ids = sorted(regions)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda i: probe_image(client, i, regions[i], pool_rows), image_ids))


def _dropped_counts(
    n_after_cutoff: int, outcomes: Sequence[ImageOutcome], points_per_image: Mapping[str, int]
) -> dict[str, int]:
    deleted = [o.image_id for o in outcomes if o.dropped == "image_deleted_at_source"]
    return {
        "annotation_after_cutoff": n_after_cutoff,
        "image_deleted_at_source": len(deleted),
        "points_of_deleted_images": sum(points_per_image[i] for i in deleted),
        "image_unreadable_header": sum(o.dropped == "image_unreadable_header" for o in outcomes),
    }


def _revision(file: AnnotationsFile, cutoff: str) -> str:
    return json.dumps(
        {"etag": file.etag, "last_modified": file.last_modified, "cutoff": cutoff},
        sort_keys=True,
        separators=(",", ":"),
    )


def _earlier_form_ids(client: Any, args: argparse.Namespace, taxonomy: Taxonomy) -> dict[str, str]:
    """Return the growth form ids by name of the taxonomy the newest registry's names come from.

    That is the registry's own taxonomy pin; a registry without one (a seed of a version that
    pinned none) is read with ``taxonomy``, the taxonomy of this ingest.
    """
    registry = newest_registry(client, args.stage_dir, DATASET_BUCKET, FAMILY)
    assert registry is not None, "previous_labels found the registry"
    if registry.taxonomy is None:
        return growth_form_ids(taxonomy)
    earlier = load_taxonomy(client, DATASET_BUCKET, registry.taxonomy, cache_dir=args.cache_dir)
    return growth_form_ids(earlier)


def run(args: argparse.Namespace, client: Any) -> int:
    """Stage the MERMAID pool part, its copy plan and the label registry under ``args.stage_dir``.

    The registry is staged even when every image is dropped; the drop counts are then logged.

    Returns:
        0 when the part is staged or reused, 1 when every image was dropped and no part staged.

    Raises:
        FileNotFoundError: No repo root holding ``uv.lock`` is found.
        ValueError: A URI is not ``s3://``.
        AnnotationsChanged: The annotations parquet was replaced during the read.
        SourceChanged: A source image was replaced between its HEAD and its read.
        PublishRefused: The git tree is dirty or unpushed, or the pinned taxonomy is not published.
        ValueError: A label's benthic attribute or growth form id is not in the pinned taxonomy.
        SchemaValidationError: The labels do not extend the family's newest label registry.
    """
    repo = publishable_repo(Path(__file__).resolve().parent)
    pin = taxonomy_pin_from_args(args)
    taxonomy = load_taxonomy(client, DATASET_BUCKET, pin, cache_dir=args.cache_dir)
    source = read_annotations(client, args.annotations_uri)
    annotations, n_after_cutoff = apply_cutoff(source.table, args.annotation_date_cutoff)
    index = group_index(client, args.stage_dir, args.cache_dir, FAMILY, GROUP)
    pool_rows = {row["image_id"]: row for row in bare_fingerprints(index.images).to_pylist()}
    outcomes = _probe_all(client, first_regions(annotations), pool_rows, args.workers)
    images, copies = _part_rows(client, outcomes, index)
    points_per_image = annotations["image_id"].astype(str).value_counts().to_dict()
    prev = previous_labels(client, args.stage_dir, args.cache_dir, FAMILY)
    known = (
        {} if prev is None else earlier_label_ids(prev, _earlier_form_ids(client, args, taxonomy))
    )
    labelled, pairs = with_label_ids(
        annotations[annotations["image_id"].astype(str).isin(images["image_id"].to_pylist())],
        known,
    )
    _require_taxonomy_ids(pairs, taxonomy)
    registry = registry_labels(prev, pairs)
    staged = stage_ingest(
        client,
        args.stage_dir,
        args.cache_dir,
        family=FAMILY,
        kind="points",
        groups=split_by_group(
            images,
            points_table(labelled),
            dropped_by_group={GROUP: _dropped_counts(n_after_cutoff, outcomes, points_per_image)},
            copies=copies,
        ),
        labels=registry,
        label_mapping=LabelMapping(
            source="identity",
            sha256=registry_sha256(registry),
            n_labels=registry.num_rows,
            n_mapped=registry.num_rows,
        ),
        taxonomy=pin,
        image_store=IMAGE_STORE,
        source=SourceInfo(
            type="mermaid-confirmed-annotations",
            uri=args.annotations_uri,
            revision=_revision(source, args.annotation_date_cutoff),
        ),
        command=_command_line(args),
        repo=repo,
    )
    jpg_ids = sorted(o.image_id for o in outcomes if o.found_as_jpg and o.row is not None)
    if jpg_ids:
        logger.info("images found only as .jpg keys: %s", jpg_ids)
    if GROUP in staged.emptied:
        logger.error("every image was dropped, no part staged: %s", staged.emptied[GROUP])
        return 1
    return 0
