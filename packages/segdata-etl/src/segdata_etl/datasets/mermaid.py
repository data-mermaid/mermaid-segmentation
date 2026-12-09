"""MERMAID's confirmed annotations: the annotations parquet, the source image headers and labels.

The annotations are read from the nightly parquet and each image's header from its source object;
each BA+GF pair becomes a label with an ``identity`` mapping, numbered from 1 in sorted pair
order. ``segdata build mermaid`` stages one version; feature vectors attach later, with
``segdata features attach``, once it is published.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import ClientError

from segdata_etl.common import versions
from segdata_etl.common.copy_plan import (
    ImageHeader,
    ImageOutcome,
    ObjectFacts,
    copy_plan,
)
from segdata_etl.common.copy_plan import probe_image as probe_source_image
from segdata_etl.common.labels import taxonomy_pin_from_args
from segdata_etl.common.points import drop_points_outside
from segdata_etl.common.s3_objects import EXTENSIONS, split_s3_uri
from segdata_etl.common.stage import stage_version
from segdata_etl.common.store_keys import stored_ids
from segdata_etl.datasets import external
from segdata_spec import DATASET_BUCKET
from segdata_spec.git import probe_repo
from segdata_spec.layout import image_prefix
from segdata_spec.manifest import ImageStore, LabelMapping, SourceInfo
from segdata_spec.read import Taxonomy
from segdata_spec.s3 import is_not_found, is_precondition_failed, norm_etag
from segdata_spec.schema import (
    IMAGES_SCHEMA,
    LABELS_SCHEMA,
    POINTS_SCHEMA,
    DatasetTables,
    count_labels,
)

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


def read_annotations(client: Any, uri: str) -> AnnotationsFile:
    """HEAD the parquet, then GET exactly that version.

    Raises:
        AnnotationsChanged: The object was replaced between the HEAD and the GET.
        ValueError: An annotation has a null ``updated_on``, so the cutoff cannot place it.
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
    n_null = int(frame["updated_on"].isna().sum())
    if n_null:
        raise ValueError(f"{uri}: {n_null} annotations have a null updated_on")
    return AnnotationsFile(frame, norm_etag(etag), head["LastModified"].isoformat())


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


def probe_image(client: Any, image_id: str, region: tuple[Any, Any]) -> ImageOutcome:
    """Decide one image from its source HEAD and its bytes."""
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
        lambda facts, header: _image_row(image_id, source_key, facts, header, region),
        found_as_jpg=source_key.endswith(".jpg"),
    )


def first_regions(annotations: pd.DataFrame) -> dict[str, tuple[Any, Any]]:
    """Map each image to the region of its first point by ``point_id``."""
    first = annotations.sort_values(["image_id", "point_id"]).drop_duplicates("image_id")
    return {
        str(row.image_id): (row.region_id, row.region_name) for row in first.itertuples(index=False)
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

    A pair in ``known`` keeps its id; the other pairs are numbered
    upward from the largest known id, from 1 when ``known`` is empty.

    Returns the annotations with a ``label_id`` column and the labels frame.
    """
    frame = annotations.assign(_gf=annotations["growth_form_id"].fillna(""))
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


def _image_sizes(rows: Sequence[Mapping[str, Any]]) -> pa.Table:
    """Return the ``image_id``, ``group``, ``width`` and ``height`` of each image row."""
    return pa.table(
        {
            "image_id": pa.array([r["image_id"] for r in rows], pa.string()),
            "group": pa.array([r["group"] for r in rows], pa.string()),
            "width": pa.array([r["width"] for r in rows], pa.int64()),
            "height": pa.array([r["height"] for r in rows], pa.int64()),
        }
    )


def _dropped_counts(
    n_after_cutoff: int,
    outcomes: Sequence[ImageOutcome],
    points_per_image: Mapping[str, int],
    out_of_bounds: Mapping[str, int],
    emptied: frozenset[str],
) -> dict[str, int]:
    deleted = [o.image_id for o in outcomes if o.dropped == "image_deleted_at_source"]
    return {
        "annotation_after_cutoff": n_after_cutoff,
        "image_deleted_at_source": len(deleted),
        "points_of_deleted_images": sum(points_per_image[i] for i in deleted),
        "image_unreadable_header": sum(o.dropped == "image_unreadable_header" for o in outcomes),
        "points_out_of_bounds": sum(out_of_bounds.values()),
        "all_points_out_of_bounds": len(emptied),
    }


def _revision(file: AnnotationsFile, cutoff: str) -> str:
    return json.dumps(
        {"etag": file.etag, "last_modified": file.last_modified, "cutoff": cutoff},
        sort_keys=True,
        separators=(",", ":"),
    )


def _labels_sha256(labels: pa.Table) -> str:
    """Hash the labels as compact JSON of ``[label_id, ba_id, growth_form]`` rows, by label_id."""
    entries = sorted(
        [row["label_id"], row["mermaid_benthic_attribute_id"], row["mermaid_growth_form"]]
        for row in labels.to_pylist()
    )
    return hashlib.sha256(json.dumps(entries, separators=(",", ":")).encode()).hexdigest()


def _iso_date(value: str) -> str:
    """Parse ``YYYY-MM-DD`` for argparse, keeping the text.

    Raises:
        argparse.ArgumentTypeError: ``value`` is not an ISO date.
    """
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{value!r} is not a YYYY-MM-DD date") from exc
    return value


def add_build_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the shared external-build options, ``--annotation-date-cutoff`` and ``--annotations-uri``."""
    external.add_build_arguments(parser)
    parser.add_argument(
        "--annotation-date-cutoff",
        type=_iso_date,
        required=True,
        help="Annotations updated after this day (YYYY-MM-DD, UTC) are left out",
    )
    parser.add_argument(
        "--annotations-uri",
        default=DEFAULT_ANNOTATIONS_URI,
        help="s3:// URI of the confirmed-annotations parquet (default: %(default)s)",
    )


def _after_cutoff(table: pd.DataFrame, cutoff: str) -> pd.Series:
    """Mark the rows updated after the end of the UTC day ``cutoff``."""
    return table["updated_on"] >= pd.Timestamp(cutoff, tz="UTC") + pd.Timedelta(days=1)


def build(args: argparse.Namespace, client: Any) -> int:
    """Stage one ``mermaid`` points version of the confirmed annotations up to the cutoff.

    Each image is planned as a copy from ``coral-reef-training`` to ``images/mermaid/``, unless the
    image store holds its bytes at the unsuffixed key; changed bytes get a ``~<crc8>`` key. An
    image missing at the source or with an unreadable header is dropped with its points. A point
    outside its image is dropped, and an image left with no point is dropped with its copy.

    Returns:
        0 once the version is staged.

    Raises:
        FileNotFoundError: No repo root holding ``uv.lock`` is found.
        PublishRefused: The pinned taxonomy is not published.
        AnnotationsChanged: The annotations parquet was replaced during the read.
        SourceChanged: A source image was replaced between its HEAD and its read.
        ValueError: A URI is not ``s3://``, or a label's benthic attribute or growth form id is not
            in the pinned taxonomy.
        SchemaValidationError: A table fails its schema or the cross-table rules.
    """
    repo = probe_repo(Path(__file__).resolve().parent)
    taxonomy = external.load_pinned_taxonomy(args, client)
    source = read_annotations(client, args.annotations_uri)
    after_cutoff = _after_cutoff(source.table, args.annotation_date_cutoff)
    annotations = source.table[~after_cutoff]
    regions = first_regions(annotations)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        outcomes = list(pool.map(lambda i: probe_image(client, i, regions[i]), sorted(regions)))
    probed = [o.row for o in outcomes if o.row is not None]
    keyed, image_matches, _ = external.store_keyed_rows(
        client,
        IMAGE_PREFIX,
        stored_ids(client, IMAGE_PREFIX),
        probed,
        workers=args.workers,
        suffix_image=_suffixed_key,
    )
    kept = annotations[annotations["image_id"].astype(str).isin([r["image_id"] for r in keyed])]
    labelled, pairs = with_label_ids(kept, {})
    _require_taxonomy_ids(pairs, taxonomy)
    labels = pa.Table.from_pylist(_pair_rows(pairs), schema=LABELS_SCHEMA)
    points, out_of_bounds, emptied = drop_points_outside(
        points_table(labelled), _image_sizes(keyed)
    )
    keyed = [row for row in keyed if row["image_id"] not in emptied]
    points_per_image = annotations["image_id"].astype(str).value_counts().to_dict()
    stage_version(
        args.stage_dir,
        repo=repo,
        client=client,
        dataset=FAMILY,
        kind="points",
        tables=DatasetTables(
            images=pa.Table.from_pylist(keyed, schema=IMAGES_SCHEMA),
            labels=labels,
            label_counts=count_labels(points),
            points=points,
        ),
        image_store=versions.image_store(DATASET_BUCKET, FAMILY),
        etl_command=external.build_command(
            FAMILY,
            args,
            [
                "--annotations-uri",
                args.annotations_uri,
                "--annotation-date-cutoff",
                args.annotation_date_cutoff,
            ],
        ),
        source=SourceInfo(
            type="mermaid-confirmed-annotations",
            uri=args.annotations_uri,
            revision=_revision(source, args.annotation_date_cutoff),
        ),
        label_mapping=LabelMapping(
            source="identity",
            sha256=_labels_sha256(labels),
            n_labels=labels.num_rows,
            n_mapped=labels.num_rows,
        ),
        dropped=_dropped_counts(
            int(after_cutoff.sum()), outcomes, points_per_image, out_of_bounds, emptied
        ),
        taxonomy=taxonomy_pin_from_args(args),
        copies=copy_plan(
            [row for row in keyed if row["image_id"] not in image_matches],
            src_bucket=SOURCE_BUCKET,
            src_key=_source_key,
            dst_prefix=IMAGE_PREFIX,
        ),
    )
    return 0
