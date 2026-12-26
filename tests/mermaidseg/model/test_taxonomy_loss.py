"""KL coherence loss on a toy order -> family -> genus taxonomy."""

from __future__ import annotations

import logging
import math

import pandas as pd
import pytest
import torch

from mermaidseg.config import REPO_ROOT, TrainingConfig
from mermaidseg.dataset_reconciliation.concept_ranks import TAXONOMIC_CONCEPTS, ConceptLayout
from mermaidseg.dataset_reconciliation.concept_schema import ConceptSchema
from mermaidseg.dataset_reconciliation.concepts import (
    DEFAULT_CLASS_TO_CONCEPTS_CSV,
)
from mermaidseg.dataset_reconciliation.taxonomy_tree import TaxonomyTree, build_taxonomy_tree
from mermaidseg.model import taxonomy_loss as taxonomy_loss_module
from mermaidseg.model.taxonomy_loss import (
    TaxonomicCoherenceLoss,
    TaxonomicLoss,
    build_parent_matrices,
    build_taxonomic_loss,
)
from tests.conftest import training_config

ORDERS = ["scleractinia", "alcyonacea"]
FAMILIES = ["acroporidae", "poritidae", "alcyoniidae"]
GENERA = ["acropora", "montipora", "isopora", "porites", "goniopora", "sarcophyton", "sinularia"]
PATHS: list[tuple[str | None, ...]] = [
    ("scleractinia", "acroporidae", "acropora"),
    ("scleractinia", "acroporidae", "montipora"),
    ("scleractinia", "acroporidae", "isopora"),
    ("scleractinia", "poritidae", "porites"),
    ("scleractinia", "poritidae", "goniopora"),
    ("alcyonacea", "alcyoniidae", "sarcophyton"),
    ("alcyonacea", "alcyoniidae", "sinularia"),
]
ORDER_PROBS = [0.80, 0.20]
FAMILY_PROBS = [0.60, 0.25, 0.15]
GENUS_PROBS = [0.08, 0.25, 0.04, 0.33, 0.12, 0.10, 0.08]


def _encode(classes: list[str], value: str | None) -> list[int]:
    """Taxonomic channel encoding: 2 for the class, 1 for its siblings, all 0 if not given."""
    if value is None:
        return [0] * len(classes)
    return [2 if c == value else 1 for c in classes]


def _layout(ranks: dict[str, list[str]]) -> ConceptLayout:
    return ConceptLayout.from_channel_names(
        f"{rank}__{value}" for rank, classes in ranks.items() for value in classes
    )


def _concept_row(ranks: dict[str, list[str]], path: tuple[str | None, ...]) -> list[int]:
    return [
        v
        for classes, value in zip(ranks.values(), path, strict=True)
        for v in _encode(classes, value)
    ]


def _tree(ranks: dict[str, list[str]], paths: list[tuple[str | None, ...]]) -> TaxonomyTree:
    """Taxonomy tree from ``class_to_concepts.csv``-style rows; ``None`` is ``not_given``."""
    rows = [
        {"source_dataset_source": "toy", **dict(zip(ranks, path, strict=True))} for path in paths
    ]
    return build_taxonomy_tree(ranks=tuple(ranks), df=pd.DataFrame(rows).fillna("not_given"))


RANKS = {"order": ORDERS, "family": FAMILIES, "genus": GENERA}


def _pixels(paths: list[tuple[str | None, ...]], dtype=torch.float32):
    """One image with one pixel per path; logits are log of the spec probabilities."""
    labels = torch.tensor([_concept_row(RANKS, path) for path in paths]).T  # (C, W)
    probs = torch.tensor(ORDER_PROBS + FAMILY_PROBS + GENUS_PROBS, dtype=dtype)
    logits = probs.log()[:, None].expand(-1, len(paths)).clone()
    return logits[None, :, None, :], labels[None, :, None, :]


PIXEL_A = ("scleractinia", "acroporidae", "montipora")
PIXEL_B = ("scleractinia", "acroporidae", None)
PIXEL_C = ("scleractinia", None, None)


def test_ancestor_matrix_family_to_genus():
    ancestor = build_parent_matrices(_tree(RANKS, PATHS), _layout(RANKS))
    expected = torch.tensor(
        [
            [1, 1, 1, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 0, 0],
            [0, 0, 0, 0, 0, 1, 1],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(ancestor[(1, 2)], expected)
    assert set(ancestor) == {(0, 1), (1, 2)}  # adjacent ranks only


def test_none_is_not_a_descendant_of_concrete_taxa():
    ranks = {"order": ["alcyonacea", "none"], "family": ["alcyoniidae", "none"]}
    paths = [("alcyonacea", "alcyoniidae"), ("alcyonacea", "none"), ("none", "none")]
    ancestor = build_parent_matrices(_tree(ranks, paths), _layout(ranks))
    assert ancestor[(0, 1)].tolist() == [[1, 0], [0, 1]]


def test_parent_matrices_from_class_to_concepts():
    """The real CSV maps onto the run's concept channels, with Turbinaria split by lineage."""
    sources = {"benthos_yuval", "catlin_seaview", "coralnet", "coralscapes_v2", "mermaid"}
    layout = ConceptSchema.from_csv(DEFAULT_CLASS_TO_CONCEPTS_CSV, sources=sources).layout
    matrices = build_parent_matrices(build_taxonomy_tree(DEFAULT_CLASS_TO_CONCEPTS_CSV), layout)

    ranks = {rank.rank: list(rank.values) for rank in layout.ranks}
    families, genera = ranks["family"], ranks["genus"]
    family_genus = matrices[(4, 5)]
    assert family_genus.shape == (len(families), len(genera))
    assert family_genus[families.index("acroporidae"), genera.index("acropora")] == 1
    assert family_genus.sum(dim=0).max() == 1  # every genus has one family
    coral_parents = {
        families[i] for i in family_genus[:, genera.index("turbinaria_coral")].nonzero().flatten()
    }
    algae_parents = {
        families[i] for i in family_genus[:, genera.index("turbinaria_algae")].nonzero().flatten()
    }
    assert coral_parents == {"dendrophylliidae"}
    assert algae_parents == {"sargassaceae"}
    assert family_genus[families.index("none"), genera.index("none")] == 1
    assert family_genus[:, genera.index("none")].sum() == 1  # never a child of a real taxon


def test_channels_missing_from_tree_raise():
    with pytest.raises(ValueError, match="missing from the taxonomy tree"):
        build_parent_matrices(_tree(RANKS, PATHS[:-1]), _layout(RANKS))  # no sinularia


# --- KL coherence loss -------------------------------------------------------------------------


def _coherence(**kwargs) -> TaxonomicCoherenceLoss:
    return TaxonomicCoherenceLoss(_tree(RANKS, PATHS), _layout(RANKS), **kwargs)


def _logits(order, family, genus, num_pixels: int = 1, dtype=torch.float32) -> torch.Tensor:
    probs = torch.tensor(order + family + genus, dtype=dtype)
    return probs.log()[None, :, None, None].expand(1, -1, 1, num_pixels).clone()


def _no_labels(num_pixels: int = 1) -> torch.Tensor:
    return torch.zeros(1, 1, num_pixels, dtype=torch.long)


KL_ORDER_FAMILY = 0.8 * math.log(0.8 / 0.85) + 0.2 * math.log(0.2 / 0.15)
KL_FAMILY_GENUS = sum(
    p * math.log(p / q) for p, q in zip(FAMILY_PROBS, [0.37, 0.45, 0.18], strict=True)
)


def test_kl_spec_example_values():
    logits = _logits(ORDER_PROBS, FAMILY_PROBS, GENUS_PROBS)
    total, components = _coherence()(logits, _no_labels())
    assert components["kl/order->family"] == pytest.approx(KL_ORDER_FAMILY, abs=1e-6)
    assert components["kl/family->genus"] == pytest.approx(KL_FAMILY_GENUS, abs=1e-6)
    assert total.item() == pytest.approx(0.1248, abs=1e-4)


def test_kl_gradients_follow_stop_grad():
    logits = _logits(ORDER_PROBS, FAMILY_PROBS, GENUS_PROBS).requires_grad_(True)
    _coherence()(logits, _no_labels())[0].backward()
    grad = logits.grad[0, :, 0, 0]
    assert torch.all(grad[:2] == 0)
    torch.testing.assert_close(
        grad[2:5], torch.tensor([0.0353, 0.0147, -0.0500]), atol=1e-4, rtol=0
    )
    parent_ratio = [0.6 / 0.37] * 3 + [0.25 / 0.45] * 2 + [0.15 / 0.18] * 2
    expected = torch.tensor(
        [p * (1 - ratio) for p, ratio in zip(GENUS_PROBS, parent_ratio, strict=True)]
    )
    torch.testing.assert_close(grad[5:], expected, atol=1e-6, rtol=0)


def test_kl_matches_naive_probability_sum():
    torch.manual_seed(0)
    logits = torch.randn(1, 12, 1, 3)
    ancestor = build_parent_matrices(_tree(RANKS, PATHS), _layout(RANKS))
    order, family, genus = (
        logits[0, s, 0].softmax(dim=0) for s in (slice(0, 2), slice(2, 5), slice(5, 12))
    )
    expected = 0.0
    for p, fine, parents in [(order, family, ancestor[(0, 1)]), (family, genus, ancestor[(1, 2)])]:
        q = parents @ fine
        expected += (p * (p.log() - q.log())).sum(dim=0).mean()
    total, _ = _coherence()(logits, _no_labels(3))
    assert total.item() == pytest.approx(expected.item(), abs=1e-5)


def test_kl_gradcheck_without_stop_grad():
    loss = _coherence(stop_grad_coarse=False)
    labels = _no_labels(3)
    logits = torch.randn(1, 12, 1, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: loss(x, labels)[0], (logits,))


def test_coherence_handles_taxonomy_defects(caplog):
    ranks = {
        "family": ["acroporidae", "fungiidae", "lithophyllaceae", "corallinaceae"],
        "genus": ["acropora", "lithophyllum", "orphan"],
    }
    paths = [
        ("acroporidae", "acropora"),
        ("fungiidae", None),
        ("lithophyllaceae", "lithophyllum"),
        ("corallinaceae", "lithophyllum"),
        (None, "orphan"),
    ]
    with caplog.at_level(logging.WARNING):
        loss = TaxonomicCoherenceLoss(_tree(ranks, paths), _layout(ranks))
    for name in ("fungiidae", "orphan", "lithophyllum"):
        assert name in caplog.text
    torch.testing.assert_close(loss.groups_0, torch.tensor([[1.0, 0.0], [0.0, 0.5], [0.0, 0.5]]))
    # Restricted & renormalised: p over {acroporidae, lithophyllaceae, corallinaceae} = [.5, .25, .25],
    # q = [p(acropora), p(lithophyllum)/2, p(lithophyllum)/2] = [.5, .25, .25] -> coherent.
    logits = torch.tensor([0.3, 0.4, 0.15, 0.15, 0.4, 0.4, 0.2]).log()[None, :, None, None]
    total, _ = loss(logits, torch.zeros(1, 1, 1, dtype=torch.long))
    assert total.item() == pytest.approx(0.0, abs=1e-6)


def test_taxonomic_loss_scales_kl_term():
    concept_logits = _logits(ORDER_PROBS, FAMILY_PROBS, GENUS_PROBS)
    target_labels = _no_labels()
    loss = TaxonomicLoss(_tree(RANKS, PATHS), _layout(RANKS), kl_weight=0.5)
    total, components = loss(concept_logits, target_labels)

    kl = (KL_ORDER_FAMILY + KL_FAMILY_GENUS) / len(TAXONOMIC_CONCEPTS)
    assert components["kl"] == pytest.approx(kl, abs=1e-6)
    assert total.item() == pytest.approx(0.5 * components["kl"], abs=1e-6)


def test_taxonomic_loss_disabled_is_zero():
    concept_logits, _ = _pixels([PIXEL_A, PIXEL_B, PIXEL_C])
    loss = TaxonomicLoss(_tree(RANKS, PATHS), _layout(RANKS))
    total, components = loss(concept_logits, torch.tensor([[[1, 2, 2]]]))

    assert loss.coherence_loss is None
    assert total.item() == 0.0 and components == {}


def _training_cfg(kl_weight: float) -> TrainingConfig:
    return training_config(
        concept_mapping_path="configs/class_to_concepts.csv",
        taxonomic_loss={
            "ambiguity_policy": "permissive",
            "kl_weight": kl_weight,
            "kl_stop_grad_coarse": True,
        },
    )


@pytest.mark.parametrize("kl_weight", [0, -0.1])
def test_build_taxonomic_loss_returns_none_for_a_non_positive_weight(kl_weight):
    assert build_taxonomic_loss(_training_cfg(kl_weight), _layout(RANKS)) is None


def test_build_taxonomic_loss_builds_the_loss_from_the_repo_mapping(monkeypatch):
    seen: dict = {}

    def _build_tree(path, ambiguity_policy):
        seen.update(path=path, ambiguity_policy=ambiguity_policy)
        return _tree(RANKS, PATHS)

    monkeypatch.setattr(taxonomy_loss_module, "build_taxonomy_tree", _build_tree)
    loss = build_taxonomic_loss(_training_cfg(0.5), _layout(RANKS))

    assert isinstance(loss, TaxonomicLoss)
    assert loss.kl_weight == 0.5
    assert loss.coherence_loss is not None
    assert seen == {
        "path": REPO_ROOT / "configs" / "class_to_concepts.csv",
        "ambiguity_policy": "permissive",
    }


@pytest.mark.parametrize("kl", [0.0, 0.5])
def test_rank_relu_composes_with_kl_and_backpropagates(kl):
    tree, layout = _tree(RANKS, PATHS), _layout(RANKS)
    logits = _logits(ORDER_PROBS, FAMILY_PROBS, GENUS_PROBS).requires_grad_()
    loss = TaxonomicLoss(tree, layout, kl_weight=kl, rank_relu_weight=0.2)
    total, parts = loss(logits, _no_labels())
    base, _ = TaxonomicLoss(tree, layout, kl_weight=kl)(logits, _no_labels())
    # Only Porites (0.33) exceeds Poritidae (0.25).
    expected = 0.08 / len(TAXONOMIC_CONCEPTS)
    assert parts["rank_relu"].item() == pytest.approx(expected, abs=1e-6)
    torch.testing.assert_close(total, base + 0.2 * expected)
    total.backward()
    assert logits.grad[:, 2:5].abs().sum() > 0 and logits.grad[:, 5:].abs().sum() > 0
    assert torch.isfinite(logits.grad).all()


def test_rank_relu_uses_all_parents_and_skips_none_and_orphans():
    ranks = {"order": ["a", "b", "none"], "family": ["x", "y", "none"]}
    paths = [("a", "x"), ("b", "x"), (None, "y"), ("none", "none")]
    loss = TaxonomicLoss(_tree(ranks, paths), _layout(ranks), rank_relu_weight=1.0)
    for probs in [[0.4, 0.4, 0.2, 0.6, 0.1, 0.3], [0.1, 0.1, 0.8, 0.1, 0.85, 0.05]]:
        logits = torch.tensor(probs).log().view(1, -1, 1, 1)
        total, _ = loss(logits, _no_labels())
        assert total.item() == 0.0


def test_build_relu_without_kl(monkeypatch):
    cfg = training_config(taxonomic_loss={"kl_weight": 0.0, "rank_relu_weight": 0.25})
    monkeypatch.setattr(
        taxonomy_loss_module, "build_taxonomy_tree", lambda *a, **kw: _tree(RANKS, PATHS)
    )
    loss = build_taxonomic_loss(cfg, _layout(RANKS))
    assert loss is not None and loss.coherence_loss is None and loss.rank_relu_loss is not None
