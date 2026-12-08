"""The MERMAID pool ingest's source reads and pure helpers: annotations, probe, label numbering, registry rows.

The ``mermaid_pool_ingest`` Kedro pipeline wires them. An image whose source ETag matches its row in
the group's pool index reuses that row with no read. Bytes equal to the pooled or stored object
keep its key; other bytes get a key suffixed with their CRC64NVME, so a published object is never
replaced. Feature vectors attach later, with the ``features_attach`` pipeline, once a version is promoted.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from botocore.exceptions import ClientError

from segdata_etl.common.copy_plan import (
    ImageHeader,
    ImageOutcome,
    ObjectFacts,
)
from segdata_etl.common.copy_plan import probe_image as probe_source_image
from segdata_etl.common.s3_objects import EXTENSIONS, split_s3_uri
from segdata_etl.pool.families import RENAMABLE_COLUMNS
from segdata_spec import DATASET_BUCKET
from segdata_spec.layout import image_prefix
from segdata_spec.manifest import ImageStore
from segdata_spec.read import Taxonomy
from segdata_spec.s3 import is_not_found, is_precondition_failed, norm_etag
from segdata_spec.schema import LABELS_SCHEMA, POINTS_SCHEMA

FAMILY = "mermaid"
SOURCE_BUCKET = "coral-reef-training"
SOURCE_IMAGE_PREFIX = "mermaid/"
IMAGE_PREFIX = image_prefix(FAMILY)
IMAGE_STORE = ImageStore(bucket=DATASET_BUCKET, prefix=IMAGE_PREFIX, owner="segdata")
GROUP = "mermaid"
ANNOTATOR = "default"


class AnnotationsChanged(Exception):
    """The annotations parquet was rewritten between the HEAD and the GET of one ingest."""


@dataclass(frozen=True)
class AnnotationsFile:
    """The annotations table, the object version it was read from, and the object's URI."""

    table: pd.DataFrame
    etag: str
    last_modified: str
    uri: str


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
    return AnnotationsFile(frame, norm_etag(etag), head["LastModified"].isoformat(), uri)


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


def source_key(row: Mapping[str, Any]) -> str:
    """Return the source object key recorded in the image row's ``attrs``."""
    return str(json.loads(row["attrs"])["source_key"])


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


def require_taxonomy_ids(pairs: pd.DataFrame, taxonomy: Taxonomy) -> None:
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


def suffixed_key(row: Mapping[str, Any], suffix: str) -> str:
    """Return the key ``<image_id>~<suffix>.<ext>`` of changed bytes of a pooled image."""
    return f"{row['image_id']}~{suffix}.{EXTENSIONS[row['media_type']]}"


def dropped_counts(
    n_after_cutoff: int, outcomes: Sequence[ImageOutcome], points_per_image: Mapping[str, int]
) -> dict[str, int]:
    """Count what the part drops: late annotations, deleted images with their points, unreadable headers."""
    deleted = [o.image_id for o in outcomes if o.dropped == "image_deleted_at_source"]
    return {
        "annotation_after_cutoff": n_after_cutoff,
        "image_deleted_at_source": len(deleted),
        "points_of_deleted_images": sum(points_per_image[i] for i in deleted),
        "image_unreadable_header": sum(o.dropped == "image_unreadable_header" for o in outcomes),
    }


def revision(file: AnnotationsFile, cutoff: str) -> str:
    """Return the source revision, the annotations object's ETag and modified time and the cutoff, as JSON."""
    return json.dumps(
        {"etag": file.etag, "last_modified": file.last_modified, "cutoff": cutoff},
        sort_keys=True,
        separators=(",", ":"),
    )
