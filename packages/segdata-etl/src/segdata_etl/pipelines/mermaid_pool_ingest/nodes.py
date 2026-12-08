"""Pure nodes of the MERMAID pool ingest: every decision, and no read or write."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any, TypeGuard

import pandas as pd
import pyarrow as pa

from segdata_etl.catalog_datasets import PinnedTaxonomy, PoolFamilyState, StagingRequest
from segdata_etl.common.copy_plan import ImageOutcome, copy_plan
from segdata_etl.common.versions import bare_fingerprints
from segdata_etl.datasets import mermaid
from segdata_etl.datasets.mermaid import AnnotationsFile
from segdata_etl.io_nodes import RegistryTaxonomy
from segdata_etl.pipelines import pool_keying
from segdata_etl.pool.index import PoolIndex, pool_index
from segdata_etl.pool.ingest import split_by_group
from segdata_spec.git import Publishable
from segdata_spec.manifest import LabelMapping, SourceInfo
from segdata_spec.schema import IMAGES_SCHEMA

logger = logging.getLogger(__name__)


def _is_iso_date(value: object) -> TypeGuard[str]:
    """Kedro's ``--params`` parser turns ``20260812`` into an int, which is not a date here."""
    if not isinstance(value, str):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def check_inputs(
    repo: Publishable,
    taxonomy: PinnedTaxonomy,
    annotations: AnnotationsFile,
    cutoff: object,
) -> tuple[Publishable, pd.DataFrame, int]:
    """Keep the annotations updated through the end of the ``cutoff`` day (UTC); count the rest.

    ``repo`` passes through and ``taxonomy`` is only loaded: Kedro loads the inputs in order, so
    an unpublishable tree and an unpublished taxonomy pin are refused before the annotations read.

    Returns:
        The repo, the kept annotations and the number after the cutoff.

    Raises:
        ValueError: ``cutoff`` is not an ISO date string, None when its runtime param is not given.
    """
    if not _is_iso_date(cutoff):
        raise ValueError(
            f"mermaid_pool_ingest needs `annotation_date_cutoff` as YYYY-MM-DD, got {cutoff!r}; "
            "set its runtime param with kedro run --params (see conf/base/parameters.yml)"
        )
    table = annotations.table
    keep = table["updated_on"] < pd.Timestamp(cutoff, tz="UTC") + pd.Timedelta(days=1)
    return repo, table[keep], int((~keep).sum())


def regions(annotations: pd.DataFrame) -> dict[str, tuple[Any, Any]]:
    """Map each image to the region of its first point by ``point_id``."""
    return mermaid.first_regions(annotations)


def _group_index(state: PoolFamilyState) -> PoolIndex:
    """A first ingest finds no ``mermaid`` part, so its index holds no image."""
    if mermaid.GROUP in state.indexes:
        return state.indexes[mermaid.GROUP]
    return pool_index(IMAGES_SCHEMA.empty_table(), frozenset())


def pool_rows(checked_repo: Publishable, state: PoolFamilyState) -> dict[str, dict[str, Any]]:
    """Return the ``mermaid`` group's pool rows by image id, their source fingerprints bare.

    ``checked_repo`` is only a dependency: the pool is read after ``check_inputs`` has run.
    """
    images = bare_fingerprints(_group_index(state).images)
    return {row["image_id"]: row for row in images.to_pylist()}


def split_outcomes(
    outcomes: Sequence[ImageOutcome], state: PoolFamilyState
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the reused rows, verbatim from the pool index, and the probed rows.

    A reused row keeps its stored source fingerprint, quotes included, so an unchanged part keeps
    its content.
    """
    verbatim = {row["image_id"]: row for row in _group_index(state).images.to_pylist()}
    reused = [verbatim[o.image_id] for o in outcomes if o.row is not None and o.reused]
    probed = [o.row for o in outcomes if o.row is not None and not o.reused]
    return reused, probed


def assign_keys(
    rows: Sequence[dict[str, Any]],
    state: PoolFamilyState,
    heads: Mapping[str, tuple[int, str] | None],
) -> tuple[list[dict[str, Any]], frozenset[str]]:
    """Key each probed row through the pool; return the rows and the keys already pooled.

    Changed bytes of a pooled or stored image get ``<image_id>~<crc8>.<ext>``.
    """
    # MERMAID rows have no mask, so the mask key builder is never called.
    return pool_keying.assign_keys(rows, state, heads, mermaid.suffixed_key, mermaid.suffixed_key)


def number_labels(
    annotations: pd.DataFrame,
    outcomes: Sequence[ImageOutcome],
    state: PoolFamilyState,
    earlier: RegistryTaxonomy,
    taxonomy: PinnedTaxonomy,
) -> tuple[pd.DataFrame, pa.Table]:
    """Number the kept images' BA+GF pairs against the newest registry; return them and the registry.

    The registry's growth form names resolve through the taxonomy it pins, else through this
    ingest's taxonomy.

    Raises:
        ValueError: A growth form name of the earlier registry is not in its taxonomy, or a label's
            benthic attribute or growth form id is not in the pinned taxonomy.
    """
    prev = state.snapshot.previous_labels
    names = taxonomy.taxonomy if earlier.taxonomy is None else earlier.taxonomy
    known = {} if prev is None else mermaid.earlier_label_ids(prev, mermaid.growth_form_ids(names))
    kept = {o.image_id for o in outcomes if o.row is not None}
    labelled, pairs = mermaid.with_label_ids(
        annotations[annotations["image_id"].astype(str).isin(kept)], known
    )
    mermaid._require_taxonomy_ids(pairs, taxonomy.taxonomy)
    return labelled, mermaid.registry_labels(prev, pairs)


def _copies(
    rows: Sequence[dict[str, Any]], pooled: frozenset[str], state: PoolFamilyState
) -> list[dict[str, Any]]:
    """Plan the copy of each row whose key no published part names and the store does not hold."""
    held = _group_index(state).published_keys | pooled
    return copy_plan(
        [row for row in rows if row["key"] not in held],
        src_bucket=mermaid.SOURCE_BUCKET,
        src_key=mermaid._source_key,
        dst_prefix=mermaid.IMAGE_PREFIX,
    )


def staging_request(
    *,
    outcomes: Sequence[ImageOutcome],
    reused: Sequence[dict[str, Any]],
    keyed: Sequence[dict[str, Any]],
    pooled: frozenset[str],
    state: PoolFamilyState,
    annotations: pd.DataFrame,
    n_after_cutoff: int,
    labelled: pd.DataFrame,
    registry: pa.Table,
    source: AnnotationsFile,
    cutoff: str,
    taxonomy: PinnedTaxonomy,
    repo: Publishable,
    run_command: str,
) -> StagingRequest:
    """Assemble the registry and the ``mermaid`` part; each unpooled image is a planned copy."""
    rows = sorted([*reused, *keyed], key=lambda row: row["image_id"])
    points_per_image = annotations["image_id"].astype(str).value_counts().to_dict()
    return StagingRequest(
        mask_files={},
        family=mermaid.FAMILY,
        kind="points",
        groups=split_by_group(
            pa.Table.from_pylist(rows, schema=IMAGES_SCHEMA),
            mermaid.points_table(labelled),
            dropped_by_group={
                mermaid.GROUP: mermaid._dropped_counts(n_after_cutoff, outcomes, points_per_image)
            },
            copies=_copies(rows, pooled, state),
        ),
        labels=registry,
        label_mapping=LabelMapping(
            source="identity",
            sha256=mermaid.registry_sha256(registry),
            n_labels=registry.num_rows,
            n_mapped=registry.num_rows,
        ),
        taxonomy=taxonomy.pin,
        image_store=mermaid.IMAGE_STORE,
        source=SourceInfo(
            type="mermaid-confirmed-annotations",
            uri=source.uri,
            revision=mermaid._revision(source, cutoff),
        ),
        release_dropped=None,
        command=run_command,
        repo=repo,
    )


def log_jpg_ids(outcomes: Sequence[ImageOutcome]) -> None:
    """Log the kept images found only under a ``.jpg`` source key."""
    jpg_ids = sorted(o.image_id for o in outcomes if o.found_as_jpg and o.row is not None)
    if jpg_ids:
        logger.info("images found only as .jpg keys: %s", jpg_ids)
