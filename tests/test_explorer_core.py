"""Tests for the concept explorer demo logic (``demo/explorer_core.py``)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

from explorer_core import (  # noqa: E402
    ADD,
    REMOVE,
    ConceptCatalog,
    MaskEdit,
    ViewInputs,
    ancestor_lifts,
    compose_edit_view,
    compose_view,
    evaluate_rule,
    pixel_readout_html,
    rule_atoms,
    taxonomy_colors,
    write_masks_zip,
)

from mermaidseg.model.concept_expr import ConceptExpressionError  # noqa: E402

NAMES = [
    "kingdom__animalia",
    "kingdom__none",
    "order__scleractinia",
    "family__acroporidae",
    "family__poritidae",
    "genus__acropora",
    "genus__montipora",
    "genus__porites",
    "genus__none",
    "branching",
    "massive",
    "live",
    "bleached",
    "sand",
    "water surface",
]
H, W = 4, 6


@pytest.fixture
def catalog(tmp_path: Path) -> ConceptCatalog:
    csv = tmp_path / "taxonomy.csv"
    csv.write_text(
        "kingdom,phylum,class,order,family,genus\n"
        "animalia,cnidaria,hexacorallia,scleractinia,acroporidae,acropora\n"
        "animalia,cnidaria,hexacorallia,scleractinia,acroporidae,montipora\n"
        "animalia,cnidaria,hexacorallia,scleractinia,poritidae,porites\n"
        "none,none,none,none,none,none\n"
    )
    return ConceptCatalog(NAMES, csv)


def _view(probs: dict[str, np.ndarray], catalog: ConceptCatalog) -> ViewInputs:
    stack = np.zeros((len(catalog.names), H, W), dtype=np.float32)
    for name, value in probs.items():
        stack[catalog.index[name]] = value
    return ViewInputs(
        rgb=np.full((H, W, 3), 100, dtype=np.uint8),
        get_maps=lambda idx: stack[idx],
        get_class_argmax=lambda: np.zeros((H, W), dtype=np.int64),
    )


def _compose(catalog, view, selection, rules=None, **kw):
    args = {
        "threshold": 0.5,
        "binarize": False,
        "opacity": 1.0,
        "show_classes": False,
        "id2label": {0: "ignore", 1: "x"},
    }
    args.update(kw)
    return compose_view(view, catalog, selection, rules or {}, **args)


def test_catalog_groups_hide_none_and_link_lineage(catalog: ConceptCatalog) -> None:
    assert "kingdom__none" not in catalog.nodes and "genus__none" not in catalog.nodes
    assert catalog.roots["taxonomy"] == ["kingdom__animalia"]
    # phylum/class are not channels, so scleractinia hangs directly under animalia
    assert catalog.nodes["order__scleractinia"].parent == "kingdom__animalia"
    assert catalog.nodes["genus__acropora"].parent == "family__acroporidae"
    assert catalog.ancestors("genus__porites") == [
        "family__poritidae",
        "order__scleractinia",
        "kingdom__animalia",
    ]
    assert catalog.roots["morphology"] == ["branching", "massive"]
    assert catalog.roots["health"] == ["bleached", "live"]
    assert set(catalog.roots["auxiliary"]) == {"sand", "water surface"}


def test_taxonomy_colors_cover_shown_and_differ(catalog: ConceptCatalog) -> None:
    shown = ["genus__acropora", "genus__montipora", "genus__porites", "family__acroporidae"]
    colors = taxonomy_colors(catalog, shown)
    assert set(colors) == set(shown)
    assert len(set(colors.values())) == len(shown)


def test_single_concept_heatmap_and_binarize(catalog: ConceptCatalog) -> None:
    p = np.zeros((H, W), np.float32)
    p[:, :3] = 0.9
    view = _view({"genus__acropora": p}, catalog)
    img, items, caption = _compose(catalog, view, ["genus__acropora"])
    assert caption.startswith("Probability map")
    assert items[0].fraction == pytest.approx(0.5)
    assert not np.array_equal(img[0, 0], img[0, -1])

    img, items, caption = _compose(catalog, view, ["genus__acropora"], binarize=True)
    assert caption.startswith("Binarized")
    assert np.array_equal(img[0, -1], [100, 100, 100])  # below threshold: untouched
    assert not np.array_equal(img[0, 0], [100, 100, 100])


def test_fill_is_finest_rank_first_then_auxiliary(catalog: ConceptCatalog) -> None:
    fam = np.full((H, W), 0.9, np.float32)
    acro = np.zeros((H, W), np.float32)
    acro[:, :2] = 0.8
    monti = np.zeros((H, W), np.float32)
    monti[:, :1] = 0.95  # beats acropora in column 0
    sand = np.full((H, W), 0.7, np.float32)
    fam[:, 5] = 0.1  # column 5: only sand
    view = _view(
        {
            "family__acroporidae": fam,
            "genus__acropora": acro,
            "genus__montipora": monti,
            "sand": sand,
        },
        catalog,
    )
    sel = ["family__acroporidae", "sand", "genus__acropora", "genus__montipora"]
    img, items, _ = _compose(catalog, view, sel)
    fracs = {it.label: it.fraction for it in items}
    assert fracs["Montipora (genus)"] == pytest.approx(1 / 6)
    assert fracs["Acropora (genus)"] == pytest.approx(1 / 6)
    assert fracs["Acroporidae (family)"] == pytest.approx(3 / 6)
    assert fracs["Sand"] == pytest.approx(1 / 6)
    colors = {tuple(img[0, c]) for c in range(W) if c != 4}
    assert len(colors) == 4


def test_morphology_combinations_are_their_own_labels(catalog: ConceptCatalog) -> None:
    br = np.zeros((H, W), np.float32)
    br[:, :4] = 0.9
    ma = np.zeros((H, W), np.float32)
    ma[:, 2:] = 0.9
    view = _view({"branching": br, "massive": ma}, catalog)
    _, items, _ = _compose(catalog, view, ["branching", "massive"])
    fracs = {it.label: it.fraction for it in items}
    assert fracs == pytest.approx(
        {"Branching": 2 / 6, "Branching + Massive": 2 / 6, "Massive": 2 / 6}
    )


def test_health_layers(catalog: ConceptCatalog) -> None:
    live = np.zeros((H, W), np.float32)
    live[:, :3] = 0.9
    view = _view({"live": live}, catalog)
    img, items, _ = _compose(catalog, view, ["live", "massive"])
    assert img[0, 5].max() < img[0, 0].max()  # non-live pixels dimmed
    assert any(it.label.startswith("live") for it in items)


def test_rules(catalog: ConceptCatalog) -> None:
    atoms = catalog.atom_mapping()
    assert rule_atoms("branching * (1 - genus:acropora)", atoms) == ["branching", "genus:acropora"]
    assert "water_surface" in atoms and "genus:acropora" in atoms
    with pytest.raises(ConceptExpressionError):
        rule_atoms("branching * genus:nope", atoms)

    br = np.full((H, W), 0.9, np.float32)
    acro = np.zeros((H, W), np.float32)
    acro[:, :3] = 1.0
    view = _view({"branching": br, "genus__acropora": acro}, catalog)
    out = evaluate_rule("branching * (1 - genus:acropora)", atoms, view.get_maps)
    assert np.allclose(out[:, :3], 0.0) and np.allclose(out[:, 3:], 0.9)

    rules = {"br_not_acro": "branching * (1 - genus:acropora)"}
    _, items, caption = _compose(catalog, view, ["br_not_acro"], rules)
    assert caption.startswith("Probability map: rule br_not_acro")
    _, items, caption = _compose(catalog, view, ["br_not_acro", "genus__acropora"], rules)
    assert "rule outlines" in caption
    assert {it.label: it.fraction for it in items}[
        "rule br_not_acro: branching * (1 - genus:acropora)"
    ] == 0.5


def test_classes_replace_fill_and_empty_selection(catalog: ConceptCatalog) -> None:
    view = _view({}, catalog)
    img, items, caption = _compose(catalog, view, [])
    assert items == [] and np.array_equal(img, view.rgb)
    _, items, caption = _compose(catalog, view, ["genus__acropora"], show_classes=True)
    assert caption.startswith("Layers: MERMAID classes")
    assert [it.label for it in items] == ["ignore"]


def _fake_sam(h: int = H, w: int = W):
    """Fake SAM: a positive point selects its column; each negative point removes its row from that."""

    def segment(points):
        mask = np.zeros((h, w), dtype=bool)
        for x, _, lbl in points:
            if lbl == 1:
                mask[:, x] = True
        for _, y, lbl in points:
            if lbl == 0:
                mask[y, :] = False
        return mask

    return segment


def test_mask_edit_add_remove_refine_undo() -> None:
    base = np.zeros((H, W), np.float32)
    base[:, 0] = 0.9
    edit = MaskEdit("massive", base)
    sam = _fake_sam()
    assert edit.mask(0.5)[:, 0].all() and edit.mask(0.5).sum() == H

    assert edit.click(2, 1, ADD, sam) == "new"
    assert edit.mask(0.5)[:, 2].all()
    # Remove inside the last (added) object refines it: row 3 of column 2 is dropped.
    assert edit.click(2, 3, REMOVE, sam) == "refine"
    assert len(edit.objects) == 1 and edit.objects[0].points == [(2, 1, 1), (2, 3, 0)]
    assert not edit.mask(0.5)[3, 2] and edit.mask(0.5)[0, 2]
    # Remove outside the last object: a new object that cuts column 0.
    assert edit.click(0, 0, REMOVE, sam) == "new"
    assert not edit.mask(0.5)[:, 0].any()
    # Add inside the last (removed) object refines it: row 2 of column 0 comes back.
    assert edit.click(0, 2, ADD, sam) == "refine"
    assert edit.mask(0.5)[2, 0] and not edit.mask(0.5)[1, 0]
    # Threshold changes re-binarize the base under the same objects.
    assert not edit.mask(0.95)[:, 0].any()

    assert edit.undo() and edit.mask(0.5)[:, 0].sum() == 0
    edit.reset()
    assert edit.objects == [] and edit.mask(0.5).sum() == H
    assert edit.undo() and len(edit.objects) == 2


def test_ancestor_lifts_union_child_edits(catalog: ConceptCatalog) -> None:
    a = np.zeros((H, W), bool)
    a[0] = True
    m = np.zeros((H, W), bool)
    m[1] = True
    lifts = ancestor_lifts(catalog, {"genus__acropora": a, "genus__montipora": m, "massive": m})
    assert set(lifts) == {"family__acroporidae", "order__scleractinia", "kingdom__animalia"}
    assert lifts["family__acroporidae"][:2].all() and not lifts["family__acroporidae"][2:].any()


def test_edit_view_renders(catalog: ConceptCatalog) -> None:
    edit = MaskEdit("massive", np.full((H, W), 0.9, np.float32))
    edit.click(1, 1, REMOVE, _fake_sam())
    rgb = np.full((H, W, 3), 100, np.uint8)
    img, items, caption = compose_edit_view(
        rgb, edit, threshold=0.5, opacity=0.5, label="Massive", mode=REMOVE
    )
    assert img.shape == rgb.shape and caption.startswith("Editing Massive: Remove mode, 1 SAM")
    assert items[0].fraction == 5 / 6


def test_rule_names_and_tooltips(catalog: ConceptCatalog) -> None:
    assert catalog.rule_name("genus__acropora") == "genus:acropora"
    assert catalog.rule_name("water surface") == "water_surface"
    assert "Scleractinia › Acroporidae › Acropora" in catalog.tooltip("genus__acropora")
    payload = catalog.tree_payload()
    assert payload[0]["nodes"][0]["x"] == "kingdom:animalia"
    # Every rule name the tree offers resolves in rule expressions.
    atoms = catalog.atom_mapping()
    assert all(catalog.rule_name(n) in atoms for n in catalog.nodes)


def test_pixel_readout_ladder_and_skip(catalog: ConceptCatalog) -> None:
    vec = np.zeros(len(NAMES), dtype=np.float32)
    vec[catalog.index["genus__acropora"]] = 0.9
    vec[catalog.index["genus__porites"]] = 0.3
    vec[catalog.index["branching"]] = 0.8
    coral = pixel_readout_html(
        catalog,
        vec,
        np.array([0.7, 0.3], dtype=np.float32),
        {0: "hard coral", 1: "sand"},
        (1, 2),
        0.5,
        highlight={"genus__acropora": (10, 20, 30)},
    )
    assert "Acropora <small>(0.90)</small>" in coral and "rgb(10,20,30)" in coral
    assert "cx-chip-on'>Branching" in coral
    sand = pixel_readout_html(
        catalog,
        vec,
        np.array([0.2, 0.8], dtype=np.float32),
        {0: "hard coral", 1: "sand"},
        (1, 2),
        0.5,
    )
    assert "No taxonomy for <b>sand</b>" in sand and "Acropora <small>" not in sand


def test_write_masks_zip(catalog: ConceptCatalog, tmp_path: Path) -> None:
    import json
    import zipfile

    from PIL import Image

    mask = np.zeros((H, W), dtype=bool)
    mask[1:3, 2:5] = True
    out = write_masks_zip(
        tmp_path / "m.zip",
        catalog,
        {"genus__acropora": mask, "water surface": ~mask},
        {"genus__acropora": {"source": "binarized prediction", "threshold": 0.5, "sam_objects": 0}},
        "reef",
    )
    with zipfile.ZipFile(out) as zf:
        meta = json.loads(zf.read("masks.json"))
        png = np.asarray(Image.open(zf.open("genus__acropora.png")))
        assert "water_surface.png" in zf.namelist()
    assert meta["image"] == "reef"
    assert meta["masks"]["genus__acropora"]["rule_name"] == "genus:acropora"
    assert meta["masks"]["genus__acropora"]["source"] == "binarized prediction"
    assert png.shape == (H, W) and ((png == 255) == mask).all()
