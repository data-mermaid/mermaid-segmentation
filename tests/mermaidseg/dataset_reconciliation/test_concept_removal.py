"""Reading a concept-removal file and removing concepts from the concept table."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from mermaidseg.data.config import DataSection
from mermaidseg.dataset_reconciliation.artifact_meta import meta_path
from mermaidseg.dataset_reconciliation.concept_removal import (
    LABEL_COUNT_COLUMNS,
    CoverageRule,
    concept_coverage,
    concept_removal_list,
    load_concept_removal,
    section_train_label_counts,
    train_label_counts,
)
from mermaidseg.dataset_reconciliation.concept_schema import ConceptSchema
from segdata_spec.manifest import Pin
from tests.mermaidseg.conftest import concept_table, source_mask_schema
from tests.mermaidseg.data.conftest import ImageSpec, write_version


def _write_removal(tmp_path, concepts: list[str]):
    path = tmp_path / "removal.csv"
    pd.DataFrame({"concept": concepts, "kind": "x"}).to_csv(path, index=False)
    meta_path(path).write_text(yaml.safe_dump({}))
    return path


# ---------- load_concept_removal ----------


def test_load_returns_the_listed_concepts_in_file_order(tmp_path):
    path = _write_removal(tmp_path, ["tubular", "genus__porites", "bleached"])

    assert load_concept_removal(path) == ["tubular", "genus__porites", "bleached"]


@pytest.mark.parametrize("path", [None])
def test_concept_removal_list_is_empty_without_a_removal_file(path):
    assert concept_removal_list({"concept_removal": path}) == []


def test_load_without_a_sidecar_raises_file_not_found(tmp_path):
    path = tmp_path / "removal.csv"
    pd.DataFrame({"concept": ["tubular"]}).to_csv(path, index=False)

    with pytest.raises(FileNotFoundError, match="no sidecar"):
        load_concept_removal(path)


# ---------- removed_concepts ----------


# ---------- train_label_counts ----------

IMAGES = pd.DataFrame({"image_id": ["a1", "a2", "v1"], "group": ["s7", "s7", "s9"]})
LABELS = pd.DataFrame(
    {
        "label_id": [1, 2, 3, 4],
        "name": ["Acropora", " Sand ", "Unlabeled", "Porites"],
        "mermaid_benthic_attribute": [None] * 4,
    }
)
LABEL_COUNTS = pd.DataFrame(
    {
        "image_id": ["a1", "a1", "a2", "a2", "a2", "v1"],
        "label_id": [1, 2, 1, 3, 0, 4],
        "n": [2, 1, 3, 5, 9, 4],
    }
)


def test_coralnet_counts_cover_the_train_groups_without_unlabeled_with_the_source_id():
    out = train_label_counts("coralnet", LABEL_COUNTS, IMAGES, LABELS, {"s7"}, dense=False)

    assert out.to_numpy().tolist() == [
        ["coralnet", "a1", "acropora", 2, "7", False],
        ["coralnet", "a1", "sand", 1, "7", False],
        ["coralnet", "a2", "acropora", 3, "7", False],
    ]


def test_another_datasets_source_is_its_name_and_no_groups_counts_every_image():
    out = train_label_counts("mermaid", LABEL_COUNTS, IMAGES, LABELS, None, dense=False)

    assert out[["image_id", "label", "source"]].to_numpy().tolist() == [
        ["a1", "acropora", "mermaid"],
        ["a1", "sand", "mermaid"],
        ["a2", "acropora", "mermaid"],
        ["v1", "porites", "mermaid"],
    ]


def test_mermaid_labels_count_under_the_concept_row_of_their_benthic_attribute(tmp_path):
    labels = pd.DataFrame(
        {
            "label_id": [1, 2],
            "name": ["Acropora::Branching", "Acropora::"],
            "mermaid_benthic_attribute": ["Acropora", "Acropora"],
        }
    )
    counts = pd.DataFrame({"image_id": ["a1", "a2"], "label_id": [1, 2], "n": [2, 3]})
    concepts = tmp_path / "concepts.csv"
    concept_table().assign(source_dataset_source="mermaid").to_csv(concepts, index=False)
    schema = ConceptSchema.from_csv(concepts, sources={"mermaid"})

    out = train_label_counts("mermaid", counts, IMAGES, labels, None, dense=False)
    coverage = concept_coverage(out, schema)

    assert out["label"].tolist() == ["acropora", "acropora"]
    assert coverage.loc["genus__acropora", ["n_annotations", "n_images"]].tolist() == [5, 2]


def _section(pin: Pin, entry: dict[str, Any], name: str = "coralnet") -> DataSection:
    """A data section pinning ``pin`` as ``name`` with the split blocks of ``entry``."""
    return DataSection.model_validate(
        {
            "taxonomy": {"version": "20261121-ab12cd3", "manifest_sha256": "c" * 64},
            "datasets": {
                name: {
                    "version": pin.version,
                    "manifest_sha256": pin.manifest_sha256,
                    **entry,
                }
            },
        }
    )


ONE_ANNOTATOR = [("a1", 0, 0, 1)]


@pytest.mark.parametrize(
    ("entry", "points", "message"),
    [
        ({"val": {"groups": "all"}}, ONE_ANNOTATOR, "no dataset has a train block to count"),
        (
            {"train": {"groups": "all"}},
            [("a1", 0, 0, 1, "a"), ("a1", 1, 1, 1, "b")],
            r"coralnet: several annotators \['a', 'b'\]",
        ),
    ],
    ids=["no-train-block", "several-annotators-none-named"],
)
def test_section_train_label_counts_guards_raise(tmp_path, entry, points, message):
    cache_dir, _, pin = write_version(
        tmp_path,
        kind="points",
        images=[ImageSpec("a1", group="s7")],
        labels={1: "Acropora"},
        points=points,
        name="coralnet",
    )

    with pytest.raises(ValueError, match=message):
        section_train_label_counts(_section(pin, entry), cache_dir)


@pytest.mark.parametrize(
    ("kind", "image", "points", "expected"),
    [
        ("dense", ImageSpec("m1", mask=np.full((8, 8), 1, dtype=np.uint8)), (), [64, True]),
        ("points", ImageSpec("m1"), [("m1", 0, 0, 1)], [1, False]),
    ],
)
def test_counts_are_marked_dense_by_the_versions_manifest_kind_not_its_name(
    tmp_path, kind, image, points, expected
):
    cache_dir, _, pin = write_version(
        tmp_path,
        kind=kind,
        images=[image],
        labels={1: "Porites"},
        points=points,
        name="reef_masks",
    )

    out = section_train_label_counts(
        _section(pin, {"train": {"groups": "all"}}, name="reef_masks"), cache_dir
    )

    assert out[["label", "n", "dense"]].to_numpy().tolist() == [["porites", *expected]]


def test_coverage_rules():
    base = source_mask_schema()
    schema = ConceptSchema(
        channel_names=base.channel_names,
        concept_value2id=base.concept_value2id,
        num_channels=base.num_channels,
        row_by_key={
            **base.row_by_key,
            ("coralscapes_v2", "porites"): base.row_for("coralnet", "porites"),
        },
    )
    counts = []
    # acropora: 600 points over 120 images in 3 CoralNet sources -> kept.
    for i in range(120):
        counts.append(("coralnet", f"a{i}", "acropora", 5, str(i % 3), False))
    # porites: 2 dense masks (50 each) + 450 points in 1 CoralNet source, 1 non-CoralNet dataset.
    counts += [
        ("coralscapes_v2", "m0", "porites", 9999, "", True),
        ("coralscapes_v2", "m1", "porites", 1, "", True),
    ]
    for i in range(90):
        counts.append(("coralnet", f"p{i}", "porites", 5, "9", False))
    # bleached acropora: 600 points but 10 images in 2 CoralNet sources -> fails images and sources.
    for i in range(10):
        counts.append(("coralnet", f"b{i}", "bleached acropora", 60, str(i % 2), False))
    df = pd.DataFrame(counts, columns=LABEL_COUNT_COLUMNS)
    cov = concept_coverage(df, schema, CoverageRule())
    assert cov.loc["genus__acropora", "n_annotations"] == 600 + 600
    assert not cov.loc["genus__acropora", "removed"]
    assert cov.loc["genus__porites", "n_annotations"] == 450 + 2 * 50  # each mask counts 50
    assert cov.loc["genus__porites", "n_images"] == 92
    assert cov.loc["genus__porites", "fails_images"]  # 92 < 100 and only 2 non-CoralNet images
    assert cov.loc["genus__porites", "removed"]
    assert not cov.loc["genus__porites", "fails_sources"]  # a non-CoralNet dataset has it
    bleached = cov.loc["bleached"]
    assert (
        bleached["n_coralnet_sources"] == 2
        and bleached["fails_sources"]
        and bleached["fails_images"]
    )
    assert cov.loc["branching", "n_images"] == 130  # acropora + bleached acropora images


@pytest.mark.parametrize(("n_points", "removed"), [(499, True), (500, False)])
def test_annotation_rule_removes_a_concept_below_the_point_threshold(n_points, removed):
    # One image in one CoralNet source passes the lowered image and source rules.
    rule = CoverageRule(
        min_images=1, min_noncoralnet_images=1, min_annotations=500, min_coralnet_sources=1
    )
    counts = pd.DataFrame(
        [("coralnet", "a0", "acropora", n_points, "1", False)],
        columns=LABEL_COUNT_COLUMNS,
    )

    row = concept_coverage(counts, source_mask_schema(), rule).loc["genus__acropora"]

    assert row["n_annotations"] == n_points
    assert not row["fails_images"] and not row["fails_sources"]
    assert row["fails_annotations"] == removed
    assert row["removed"] == removed
