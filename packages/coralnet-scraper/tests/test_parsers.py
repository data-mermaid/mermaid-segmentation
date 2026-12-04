"""Offline tests for the CoralNet HTML parsers."""

from __future__ import annotations

from pathlib import Path

import pytest

from coralnet_scraper.errors import ContentError
from coralnet_scraper.parsers import (
    IMAGE_HREF_ID,
    BrowsePage,
    LabelsetRow,
    parse_browse_page,
    parse_export_annotations_prep_form,
    parse_image_status_counts,
    parse_labelset,
    parse_original_image_src,
    parse_points_per_image,
    parse_source_access,
    parse_source_listing,
    parse_total_images_from_source_html,
)

_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "coralnet_html"


def _fixture(name: str) -> str:
    return (_FIXTURES / name).read_text(encoding="utf-8")


def test_parse_total_images_is_zero_when_page_has_no_image_status_table():
    assert parse_total_images_from_source_html("<html><body><h1>Source</h1></body></html>") == 0


def test_parse_image_status_fixture_only_total_missing_confirmed():
    html = _fixture("source_ok.html")
    c = parse_image_status_counts(html)
    assert c.table_found is True
    assert c.total_images == 1234
    assert c.confirmed is None
    assert c.unclassified is None


def test_parse_image_status_zero_confirmed_like_public_source():
    html = _fixture("source_zero_confirmed.html")
    c = parse_image_status_counts(html)
    assert c.table_found is True
    assert c.unclassified == 40
    assert c.unconfirmed == 0
    assert c.confirmed == 0
    assert c.total_images == 40


@pytest.mark.parametrize(
    ("fixture", "exp_ok"),
    [
        ("source_ok.html", True),
        ("source_not_found.html", False),
        ("source_denied.html", False),
    ],
)
def test_parse_source_access_fixtures(fixture, exp_ok):
    html = _fixture(fixture)
    ok, err = parse_source_access(html)
    assert ok is exp_ok
    if exp_ok:
        assert err is None
    else:
        assert err is not None


def test_parse_source_access_reads_the_escaped_permission_page():
    html = "<body>Sign in Register Sorry, you don&#x27;t have permission to view this page.</body>"

    assert parse_source_access(html) == (False, "Permission denied")


@pytest.mark.parametrize(
    "description", ["contact us if you don&#x27;t have permission", "Page could not be found"]
)
def test_parse_source_access_ignores_error_phrases_on_an_overview(description):
    html = (
        f"<body><p>{description}</p><h4>Image Status</h4>"
        '<table class="detail_box_table"><tr><td>Total images:</td>'
        '<td><a href="#">5</a></td></tr></table></body>'
    )

    assert parse_source_access(html) == (True, None)


def test_parse_export_annotations_prep_form():
    html = (
        '<form id="export-annotations-prep-form">'
        '<input type="hidden" name="csrfmiddlewaretoken" value="tok123"/></form>'
    )
    assert parse_export_annotations_prep_form(html) == "tok123"


def _details_html(method: str) -> str:
    return (
        '<ul class="flexible-details"><li><span>Visibility:</span><span>Public</span></li>'
        f"<li><span>Point generation method:</span><span>{method}</span></li></ul>"
    )


def test_parse_points_per_image_from_fixture():
    assert parse_points_per_image(_fixture("source_ok.html")) == 10


@pytest.mark.parametrize(
    ("method", "points"),
    [
        ("Simple random, 200 points", 200),
        (
            "Stratified random, 2 rows x 5 columns of cells, 1 points per cell (total of 10 points)",
            10,
        ),
        ("Uniform grid, 10 rows x 10 columns (total of 100 points)", 100),
        ("Simple random, 1,500 points", 1500),
        ("Imported, 50 points", 50),
    ],
)
def test_parse_points_per_image_reads_each_method(method, points):
    assert parse_points_per_image(_details_html(method)) == points


@pytest.mark.parametrize(
    "html",
    [
        "<html><body><h1>Source</h1></body></html>",
        _details_html("Unknown method"),
        _details_html("2 rows x 5 columns of cells, 1 points per cell"),
    ],
)
def test_parse_points_per_image_is_none_when_unknown(html):
    assert parse_points_per_image(html) is None


def test_parse_labelset_returns_ids_names_and_short_codes():
    assert parse_labelset(_fixture("labelset.html")) == [
        LabelsetRow("101", "Acropora", "ACR"),
        LabelsetRow("42", "Turf algae", "TA"),
        LabelsetRow("7", "No code", ""),
    ]


def test_parse_labelset_returns_nothing_for_a_header_only_table():
    assert parse_labelset(_fixture("labelset_empty.html")) == []


def test_parse_labelset_raises_without_a_label_table():
    with pytest.raises(ContentError, match="label table"):
        parse_labelset("<html><body>No table</body></html>")


def test_parse_source_listing_returns_sorted_unique_source_ids_only():
    html = _fixture("source_listing.html")

    assert parse_source_listing(html, "https://coralnet.ucsd.edu/source/about/") == [7, 12, 100]


def test_parse_original_image_src_returns_the_image_source():
    assert (
        parse_original_image_src(_fixture("image_view.html"))
        == "https://bucket.s3.amazonaws.com/original/abc.jpg"
    )


def test_parse_original_image_src_is_none_without_the_container():
    assert parse_original_image_src("<html><body>No permission.</body></html>") is None


def test_parse_browse_page_returns_thumbs_next_link_and_form_flag():
    assert parse_browse_page(_fixture("browse_page.html")) == BrowsePage(
        thumbs=[(5, "a.jpg - Confirmed"), (6, ""), (7, "c.jpg")],
        next_href="?page=2",
        has_export_form=True,
    )


def test_parse_browse_page_without_form_or_next_link():
    html = '<span class="thumb_wrapper"><a href="/image/5/view/"><img title="a"/></a></span>'

    assert parse_browse_page(html) == BrowsePage([(5, "a")], None, False)


@pytest.mark.parametrize(
    ("href", "image_id"),
    [("/image/12/view/", "12"), ("/image/12", "12"), ("/image/12x/", None)],
)
def test_image_href_id_matches_whole_numeric_segments(href, image_id):
    match = IMAGE_HREF_ID.search(href)

    assert (match.group(1) if match else None) == image_id
