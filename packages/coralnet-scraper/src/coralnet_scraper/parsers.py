"""Pure HTML parsers for CoralNet pages (offline-testable)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from html import unescape
from typing import cast
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from bs4.element import Tag

from coralnet_scraper.errors import ContentError

IMAGE_HREF_ID = re.compile(r"/image/(\d+)(?:/|$)")
# Looser than IMAGE_HREF_ID: verification reads stored image_list.csv rows, possibly written by
# older scraper versions, so any text may follow the id.
IMAGE_PAGE_ID = re.compile(r"/image/(\d+)")
_SOURCE_PATH_RE = re.compile(r"/source/(\d+)/")
_EXPORT_FORM_ID = "export-annotations-prep-form"


def parse_source_access(html: str) -> tuple[bool, str | None]:
    """Interpret a CoralNet source main page HTTP body for accessibility.

    A page with the ``Image Status`` table is a source overview, so it is accessible whatever its
    text says: a source description can contain the error phrases below. Otherwise the body is
    unescaped first, because CoralNet writes the permission page's apostrophe as ``&#x27;``.
    """
    if _image_status_detail_table(BeautifulSoup(html, "html.parser")) is not None:
        return True, None
    text = unescape(html)
    if "Page could not be found" in text:
        return False, "Source does not exist"
    if "don't have permission" in text:
        return False, "Permission denied"
    return True, None


def _image_status_detail_table(soup: BeautifulSoup) -> Tag | None:
    """Return the ``Image Status`` table of a source overview page, or None when absent."""
    header = soup.find("h4", string="Image Status")
    if not header:
        return None
    table = header.find_next_sibling("table", class_="detail_box_table")
    return table if isinstance(table, Tag) else None


@dataclass(frozen=True)
class ImageStatusCounts:
    """Parsed from the ``Image Status`` ``detail_box_table`` on the source overview."""

    table_found: bool
    unclassified: int | None = None
    unconfirmed: int | None = None
    confirmed: int | None = None
    total_images: int | None = None


def parse_image_status_counts(html: str) -> ImageStatusCounts:
    """Extract annotation status counts where present; numeric fields ``None`` if missing."""
    soup = BeautifulSoup(html, "html.parser")
    table = _image_status_detail_table(soup)
    if not table:
        return ImageStatusCounts(table_found=False)

    uc: int | None = None
    uq: int | None = None
    cf: int | None = None
    total: int | None = None

    def _linked_int(row: Tag) -> int | None:
        link = row.find("a")
        if not link:
            return None
        try:
            return int(link.get_text().strip().replace(",", ""))
        except ValueError:
            return None

    for tr in table.find_all("tr"):
        row_text = " ".join(td.get_text() for td in tr.find_all("td"))
        val = _linked_int(tr)
        if "Unclassified:" in row_text:
            uc = val
        elif "Unconfirmed:" in row_text:
            uq = val
        elif "Confirmed:" in row_text:
            cf = val
        elif "Total images:" in row_text:
            total = val

    return ImageStatusCounts(
        table_found=True,
        unclassified=uc,
        unconfirmed=uq,
        confirmed=cf,
        total_images=total,
    )


def parse_total_images_from_source_html(html: str) -> int:
    """Extract 'Total images' count from source overview HTML; 0 if unknown."""
    c = parse_image_status_counts(html)
    if c.total_images is None:
        return 0
    return c.total_images


_TOTAL_POINTS_RE = re.compile(r"total of (\d[\d,]*) points")
_POINTS_RE = re.compile(r"(\d[\d,]*) points(?! per)")


def parse_points_per_image(html: str) -> int | None:
    """Return the points per image of the overview's point generation method, or None.

    Reads the ``Point generation method:`` item of the overview's Details list, such as
    "Simple random, 200 points" or "Stratified random, 2 rows x 5 columns of cells, 1 points
    per cell (total of 10 points)". This is the source's default; images with imported points
    can have other counts.
    """
    soup = BeautifulSoup(html, "html.parser")
    for li in soup.find_all("li"):
        spans = li.find_all("span")
        if len(spans) < 2 or spans[0].get_text().strip() != "Point generation method:":
            continue
        text = spans[1].get_text()
        match = _TOTAL_POINTS_RE.search(text)
        if match is None:
            matches = _POINTS_RE.findall(text)
            if not matches:
                return None
            value = matches[-1]
        else:
            value = match.group(1)
        points = int(value.replace(",", ""))
        return points if points > 0 else None
    return None


def classifier_plot_data_from_source_html(html: str) -> list[dict] | None:
    """Return classifierPlotData JS array decoded as Python list, or None."""
    soup = BeautifulSoup(html, "html.parser")
    for script in soup.find_all("script"):
        if script.string and "Classifier overview" in script.string:
            text = script.string
            marker = "let classifierPlotData = "
            idx = text.find(marker)
            if idx == -1:
                continue
            idx += len(marker)
            end = text.find("];", idx)
            if end == -1:
                continue
            blob = text[idx : end + 1].replace("'", '"')
            try:
                return json.loads(blob)
            except json.JSONDecodeError:
                return None
    return None


def extract_csrf_token(html: str) -> str | None:
    """Extract ``csrfmiddlewaretoken`` from any page containing a hidden input."""
    soup = BeautifulSoup(html, "html.parser")
    csrf = soup.find("input", {"name": "csrfmiddlewaretoken"})
    return cast("str | None", csrf["value"]) if csrf else None


def parse_export_annotations_prep_form(html: str) -> str | None:
    """Extract CSRF token from browse images export prep form."""
    soup = BeautifulSoup(html, "html.parser")
    form = soup.find("form", {"id": _EXPORT_FORM_ID})
    if not form:
        return None
    csrf = form.find("input", {"name": "csrfmiddlewaretoken"})
    return cast("str | None", csrf["value"]) if csrf else None


@dataclass(frozen=True)
class LabelsetRow:
    """One label of a source's labelset page."""

    label_id: str
    name: str
    short_code: str


def parse_labelset(html: str) -> list[LabelsetRow]:
    """Return the labels of a labelset page; rows without a label link are skipped.

    Raises:
        ContentError: If the page has no ``label-table``.
    """
    table = BeautifulSoup(html, "html.parser").find("table", {"id": "label-table"})
    if table is None:
        raise ContentError("Unable to find the label table")
    labels = []
    for row in table.find_all("tr")[1:]:
        cells = row.find_all("td")
        link = cells[0].find("a") if cells else None
        if link and link.get("href"):
            labels.append(
                LabelsetRow(
                    label_id=cast(str, link["href"]).split("/")[-2],
                    name=link.get_text().strip(),
                    short_code=cells[1].get_text().strip() if len(cells) > 1 else "",
                )
            )
    return labels


def parse_source_listing(html: str, base_url: str) -> list[int]:
    """Return the sorted ids of the ``/source/<id>/`` pages the listing links, relative to ``base_url``."""
    soup = BeautifulSoup(html, "html.parser")
    hrefs = [cast(str, a["href"]) for a in soup.find_all("a", href=True)]
    links = sorted(
        {
            urljoin(base_url, href)
            for href in hrefs
            if urlparse(urljoin(base_url, href)).scheme in ("http", "https")
        }
    )
    # Signed-in pages also link non-source pages under /source/, such as /source/new/.
    matches = (_SOURCE_PATH_RE.fullmatch(urlparse(lk).path) for lk in links)
    return sorted({int(m.group(1)) for m in matches if m})


def parse_original_image_src(html: str) -> str | None:
    """Return the ``src`` of the original image on an image page, or None when absent."""
    soup = BeautifulSoup(html, "html.parser")
    originals = soup.select("div#original_image_container > img")
    src = originals[0].attrs.get("src") if originals else None
    return cast("str | None", src) if src else None


@dataclass(frozen=True)
class BrowsePage:
    """A browse page: ``(image id, title)`` thumbnails, the Next link and the export form's presence."""

    thumbs: list[tuple[int, str]]
    next_href: str | None
    has_export_form: bool


def parse_browse_page(html: str) -> BrowsePage:
    """Return a browse page's thumbnails, its "Next page" link and whether it has the export form.

    A thumbnail without an ``/image/<id>/`` link is skipped; one without a title gets ``""``.
    """
    soup = BeautifulSoup(html, "html.parser")
    thumbs = []
    for wrapper in soup.find_all("span", class_="thumb_wrapper"):
        link = wrapper.find("a")
        match = IMAGE_HREF_ID.search(cast(str, link.get("href", ""))) if link else None
        if match:
            img = wrapper.find("img")
            thumbs.append((int(match.group(1)), cast(str, img.get("title", "")) if img else ""))
    next_anchor = soup.find("a", title="Next page")
    return BrowsePage(
        thumbs=thumbs,
        next_href=cast("str | None", next_anchor.get("href")) if next_anchor else None,
        has_export_form=soup.find("form", {"id": _EXPORT_FORM_ID}) is not None,
    )
