"""Offline tests for the CoralNetDownloader stage driver."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests
from botocore.exceptions import ClientError
from conftest import (
    _BASE,
    _CSV_HEADERS,
    _JPEG,
    _JPEG_HEADERS,
    _PARTIAL,
    _PREP,
    Reply,
    ScriptedServer,
    _ann_csv,
    _downloader_on,
    _http_response,
    _overview_html,
    _page_path,
    _page_reply,
    _refs,
    _script_pages,
    _site_downloader,
    _view_page,
)

from coralnet_scraper import downloader as downloader_mod
from coralnet_scraper import walker as walker_mod
from coralnet_scraper.batch_download import CIRCUIT_BREAKER_THRESHOLD, run_batch_download
from coralnet_scraper.downloader import CoralNetDownloader
from coralnet_scraper.errors import ContentError, ExportEmpty
from coralnet_scraper.models import Failure, FailureCode
from coralnet_scraper.verify import Verification

_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "coralnet_html"


def _fixture(name: str) -> str:
    return (_FIXTURES / name).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("overview", "no_confirmed", "no_images"),
    [
        (_fixture("source_zero_confirmed.html"), True, False),
        (_overview_html(0), False, True),
    ],
    ids=["zero-confirmed", "zero-images"],
)
def test_download_source_skips_a_source_without_confirmed_images_or_images(
    fake_s3, overview, no_confirmed, no_images
):
    dl = CoralNetDownloader("u", "p", s3=fake_s3)
    dl.auth.logged_in = True
    with (
        patch.object(dl.auth, "source_overview_html", return_value=overview),
        patch.object(dl, "download_metadata") as mock_meta,
        patch.object(dl.walker, "walk_source") as mock_walk,
    ):
        res = dl.download_source(5961, bucket_name="b", s3_prefix="p")
    assert res.ok is True
    assert res.errors == []
    assert res.skipped_no_confirmed is no_confirmed
    assert res.skipped_no_images is no_images
    mock_meta.assert_not_called()
    mock_walk.assert_not_called()
    assert fake_s3.objects == {}


def _failing_step_downloader(
    fake_s3, **overrides
) -> tuple[CoralNetDownloader, dict[str, MagicMock]]:
    """A downloader whose steps succeed except those overridden; returns it with its mocks.

    An override is the exception its step raises.
    """
    dl = CoralNetDownloader("u", "p", max_workers=2, s3=fake_s3)
    dl.auth.logged_in = True
    mocks = {
        name: MagicMock(return_value=None, side_effect=overrides.get(name))
        for name in ("download_metadata", "download_labelset", "download_annotations")
    }
    mocks["walk_source"] = MagicMock(
        side_effect=overrides.get("walk_source", lambda *args, progress: _refs({1: [1]}))
    )
    owners = {
        "download_metadata": dl,
        "download_labelset": dl,
        "download_annotations": dl.exporter,
        "walk_source": dl.walker,
    }
    for name, mock in mocks.items():
        setattr(owners[name], name, mock)
    dl.auth.source_overview_html = MagicMock(  # type: ignore[method-assign]
        return_value=_fixture("source_ok.html"),
        **({"side_effect": overrides["overview"]} if "overview" in overrides else {}),
    )
    dl.images._resolve_one_image_url = MagicMock(return_value="http://x/1")  # type: ignore[method-assign]
    dl.images.download_image_to_s3 = MagicMock(return_value=1)  # type: ignore[method-assign]
    return dl, mocks


def test_download_source_returns_login_failed_when_login_fails(fake_s3):
    dl, mocks = _failing_step_downloader(fake_s3)
    dl.auth.logged_in = False
    with patch.object(dl, "login", return_value=False):
        res = dl.download_source(1, bucket_name="b", s3_prefix="p")

    assert res.ok is False
    assert res.errors == [Failure(FailureCode.LOGIN_FAILED)]
    dl.auth.source_overview_html.assert_not_called()  # type: ignore[attr-defined]


def test_download_source_fails_when_the_overview_has_no_image_count(fake_s3):
    dl, mocks = _failing_step_downloader(fake_s3)
    dl.auth.source_overview_html.return_value = "<html><body>No table</body></html>"  # type: ignore[attr-defined]

    res = dl.download_source(1, bucket_name="b", s3_prefix="p")

    assert res.ok is False
    assert res.errors == [Failure(FailureCode.OVERVIEW_TOTAL_MISSING)]
    mocks["download_metadata"].assert_not_called()
    assert fake_s3.objects == {}


@pytest.mark.parametrize(
    ("step", "failure", "code"),
    [
        ("download_metadata", RuntimeError("boom"), FailureCode.METADATA_DOWNLOAD_FAILED),
    ],
)
def test_download_source_records_a_failed_step_and_still_runs_the_rest(
    fake_s3, step, failure, code
):
    dl, mocks = _failing_step_downloader(fake_s3, **{step: failure})
    res = dl.download_source(1, bucket_name="b", s3_prefix="p")

    assert res.ok is False
    assert Failure(code) in res.errors
    mocks["download_annotations"].assert_called_once()
    dl.images.download_image_to_s3.assert_called_once()  # type: ignore[attr-defined]


def test_download_source_stops_when_the_walk_fails(fake_s3):
    dl, mocks = _failing_step_downloader(fake_s3, walk_source=requests.ConnectionError("down"))
    res = dl.download_source(1, bucket_name="b", s3_prefix="p")

    assert res.ok is False
    assert res.errors == [Failure(FailureCode.IMAGE_LIST_FAILED)]
    mocks["download_annotations"].assert_not_called()


def test_download_source_passes_the_overview_points_per_image_to_the_export(fake_s3):
    dl, mocks = _failing_step_downloader(fake_s3)
    dl.download_source(1, bucket_name="b", s3_prefix="p")

    assert mocks["download_annotations"].call_args.kwargs["points_per_image"] == 10


def test_download_source_stops_after_annotations_fail(fake_s3):
    dl, mocks = _failing_step_downloader(fake_s3, download_annotations=RuntimeError("boom"))
    res = dl.download_source(1, bucket_name="b", s3_prefix="p")

    assert res.ok is False
    assert res.errors == [Failure(FailureCode.ANNOTATIONS_FAILED)]
    dl.images.download_image_to_s3.assert_not_called()  # type: ignore[attr-defined]


def test_download_source_reports_an_empty_export_apart_from_a_failed_one(fake_s3, caplog):
    dl, _ = _failing_step_downloader(fake_s3)
    del dl.exporter.download_annotations  # the real export, so its own logging is counted
    dl.exporter._export_validated = MagicMock(side_effect=ExportEmpty("header-only"))  # type: ignore[method-assign]
    res = dl.download_source(1, bucket_name="b", s3_prefix="p")

    assert res.ok is False
    assert res.errors == [Failure(FailureCode.EXPORT_EMPTY)]
    assert len([r for r in caplog.records if "empty export" in r.getMessage()]) == 1
    dl.images.download_image_to_s3.assert_not_called()  # type: ignore[attr-defined]


_CLASSIFIER_SCRIPT = """\
<script>
// Classifier overview
let classifierPlotData = [{'x': 1, 'y': 0.5, 'nimages': 100, 'traintime': 12, \
'date': '2020-01-01', 'pk': 77}, {'x': 2, 'y': 0.6, 'nimages': 200, 'traintime': 15, \
'date': '2020-02-01', 'pk': 88}];
</script>"""


def _uploaded_metadata(dl: CoralNetDownloader, fake_s3) -> pd.DataFrame:
    dl.download_metadata(9, "b", "p", overview_html=_overview_html(1234) + _CLASSIFIER_SCRIPT)
    return pd.read_csv(io.BytesIO(fake_s3.objects[("b", "p/s9/metadata.csv")]))


def test_download_metadata_uploads_classifier_history(fake_s3):
    df = _uploaded_metadata(_downloader_on(fake_s3), fake_s3)

    assert df.columns.tolist() == [
        "Classifier nbr",
        "Accuracy",
        "Trained on",
        "Date",
        "Traintime",
        "Global id",
    ]
    columns = ["Classifier nbr", "Accuracy", "Trained on", "Global id"]
    assert df[columns].to_numpy().tolist() == [[1, 0.5, 100, 77], [2, 0.6, 200, 88]]


def test_download_metadata_without_classifier_data_uploads_nothing(fake_s3):
    dl = _downloader_on(fake_s3)

    dl.download_metadata(9, "b", "p", overview_html=_overview_html(1234))

    assert fake_s3.objects == {}


_LABEL_TABLE_HTML = """\
<html><body>
<table id="label-table">
<tr><th>Name</th><th>Short Code</th></tr>
<tr><td><a href="/label/101/">Acropora</a></td><td>ACR</td></tr>
<tr><td><a href="/label/42/">Turf algae</a></td><td>TA</td></tr>
</table>
</body></html>"""


def test_download_labelset_uploads_label_ids_names_and_short_codes(fake_s3):
    dl = _downloader_on(fake_s3)

    with patch.object(dl.session, "get", return_value=_http_response(_LABEL_TABLE_HTML)) as get:
        dl.download_labelset(9, "b", "p")

    assert get.call_args.args == ("https://coralnet.ucsd.edu/source/9/labelset/",)
    assert fake_s3.objects[("b", "p/s9/labelset.csv")].decode().splitlines() == [
        "Label ID,Name,Short Code",
        "101,Acropora,ACR",
        "42,Turf algae,TA",
    ]


def test_download_labelset_uploads_nothing_without_labels(fake_s3):
    dl = _downloader_on(fake_s3)
    html = '<table id="label-table"><tr><th>Name</th></tr></table>'

    with patch.object(dl.session, "get", return_value=_http_response(html)):
        dl.download_labelset(9, "b", "p")

    assert fake_s3.objects == {}


@pytest.mark.parametrize(
    ("html", "status", "error"),
    [
        ("<html><body>No table</body></html>", 200, ContentError),
        (_LABEL_TABLE_HTML, 500, requests.HTTPError),
    ],
    ids=["no-table", "http-500"],
)
def test_download_labelset_raises_and_uploads_nothing_when_the_page_fails(
    fake_s3, html, status, error
):
    dl = _downloader_on(fake_s3)

    with (
        patch.object(dl.session, "get", return_value=_http_response(html, status)),
        pytest.raises(error),
    ):
        dl.download_labelset(9, "b", "p")

    assert fake_s3.objects == {}


@pytest.mark.parametrize("method", ["download_source", "verify_existing"])
def test_an_overview_outage_fails_with_one_overview_fetch_failure(
    http_server, fake_s3, method, caplog
):
    http_server.script("/source/1/", Reply(503))
    dl = _site_downloader(http_server, fake_s3)

    res = getattr(dl, method)(1, bucket_name="b", s3_prefix="p")

    assert res.ok is False
    assert [f.code for f in res.errors] == [FailureCode.OVERVIEW_FETCH_FAILED]
    assert len(http_server.requests_to("/source/1/")) == 6  # one fetch: 1 try + 5 retries
    assert fake_s3.objects == {}
    logged = [r for r in caplog.records if r.levelno == logging.ERROR and "Source 1" in r.message]
    assert len(logged) == 1
    assert logged[0].exc_info


@pytest.mark.parametrize(
    ("status", "errors"),
    [
        (403, [Failure(FailureCode.OVERVIEW_FORBIDDEN)]),
        (404, [Failure(FailureCode.SOURCE_INACCESSIBLE, "HTTP 404")]),
    ],
)
@pytest.mark.parametrize("method", ["download_source", "verify_existing"])
def test_an_overview_answering_403_or_404_fails_with_its_code_and_is_not_retried(
    http_server, fake_s3, status, errors, method
):
    http_server.script("/source/1/", Reply(status))
    dl = _site_downloader(http_server, fake_s3)

    res = getattr(dl, method)(1, bucket_name="b", s3_prefix="p")

    assert res.ok is False
    assert res.errors == errors
    assert len(http_server.requests_to("/source/1/")) == 1
    assert fake_s3.objects == {}


def test_a_permission_denied_overview_fails_without_writing(http_server, fake_s3):
    http_server.script("/source/1/", Reply(200, _fixture("source_denied.html").encode()))
    dl = _site_downloader(http_server, fake_s3)

    res = dl.download_source(1, bucket_name="b", s3_prefix="p")

    assert res.ok is False
    assert res.errors == [Failure(FailureCode.SOURCE_INACCESSIBLE, "Permission denied")]
    assert fake_s3.objects == {}


_MARKER = "p/s1/_complete.json"


def _script_source(
    server: ScriptedServer, pages: list[list[int]], *, titles: dict[int, str] | None = None
) -> None:
    """Script a whole source: overview, labelset, browse pages, a bulk export, every image.

    Image ``<id>`` is titled ``img<id>.jpg`` unless ``titles`` names it, and has one annotation.
    """
    titles = {i: (titles or {}).get(i, f"img{i}.jpg") for page in pages for i in page}
    server.script("/source/1/", Reply(200, _overview_html(len(titles)).encode()))
    server.script("/source/1/labelset/", Reply(200, _LABEL_TABLE_HTML.encode()))
    _script_pages(server, [[(i, titles[i]) for i in page] for page in pages])
    server.script(_PREP, Reply(200, b'{"session_data_timestamp": "t1"}'))
    rows = sorted({(t, 1, 1, 7) for t in titles.values()})
    server.script(
        "/source/1/export/serve/?session_data_timestamp=t1",
        Reply(200, _ann_csv(rows).encode(), _CSV_HEADERS),
    )
    for i in titles:
        server.script(f"/image/{i}/view/", Reply(200, _view_page(server, f"/media/{i}.jpg")))
        server.script(f"/media/{i}.jpg", Reply(200, _JPEG, _JPEG_HEADERS))


def _keys(fake_s3) -> list[str]:
    return sorted(k for (_b, k) in fake_s3.objects)


def _image_list_ids(fake_s3) -> list[int]:
    df = pd.read_csv(io.BytesIO(fake_s3.objects[("b", "p/s1/image_list.csv")]))
    return [int(page.split("/")[2]) for page in df["Image Page"]]


def test_a_clean_source_writes_its_marker_last_and_leaves_no_partial_state(http_server, fake_s3):
    _script_source(http_server, [[1, 2], [3]])
    dl = _site_downloader(http_server, fake_s3)

    res = dl.download_source(1, bucket_name="b", s3_prefix="p")

    assert (res.ok, res.errors) == (True, [])
    puts = [key for op, key in fake_s3.events if op == "put"]
    assert puts[-1] == _MARKER
    for key in ["p/s1/annotations.csv", "p/s1/image_list.csv"] + [
        f"p/s1/images/{i}.jpg" for i in (1, 2, 3)
    ]:
        assert key in puts[:-1]
    assert not [k for k in _keys(fake_s3) if k.startswith(_PARTIAL)]
    marker = json.loads(fake_s3.objects[("b", _MARKER)])
    assert (marker["total_images"], marker["warnings"]) == (3, [])


def _first_run_failing_the_export(server: ScriptedServer, fake_s3, pages: list[list[int]]):
    """Run a source whose export_prep answers 500, so the stages up to the walk are saved."""
    _script_source(server, pages)
    server.script(_PREP, Reply(500))
    res = _site_downloader(server, fake_s3).download_source(1, bucket_name="b", s3_prefix="p")
    assert res.errors == [Failure(FailureCode.ANNOTATIONS_FAILED)]
    server.script(_PREP, Reply(200, b'{"session_data_timestamp": "t1"}'))
    server.received.clear()


def test_a_restart_after_the_walk_skips_the_walk_and_finishes_the_source(http_server, fake_s3):
    _first_run_failing_the_export(http_server, fake_s3, [[1, 2], [3]])

    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p")

    assert res.ok is True
    assert http_server.requests_to(_page_path(2)) == []
    assert len(http_server.requests_to(_BASE)) == 1  # the export's own form fetch
    assert http_server.requests_to("/source/1/labelset/") == []
    assert len(http_server.requests_to(_PREP)) == 1
    assert ("b", _MARKER) in fake_s3.objects


def test_a_restart_after_the_total_changed_discards_partial_state_and_walks_again(
    http_server, fake_s3
):
    _first_run_failing_the_export(http_server, fake_s3, [[1, 2], [3]])
    _script_source(http_server, [[1, 2], [3, 4]])

    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p")

    assert res.ok is True
    assert len(http_server.requests_to(_BASE)) == 2  # the walk's page 1, then the export
    assert len(http_server.requests_to(_page_path(2))) == 1
    assert len(http_server.requests_to("/source/1/labelset/")) == 1
    assert _image_list_ids(fake_s3) == [1, 2, 3, 4]
    assert json.loads(fake_s3.objects[("b", _MARKER)])["total_images"] == 4


def test_a_failed_verification_writes_no_marker_and_discards_partial_state(
    http_server, fake_s3, monkeypatch
):
    _script_source(http_server, [[1, 2]])
    failed = Verification(failures=[Failure(FailureCode.IMAGE_OBJECTS_MISSING, "1")])
    monkeypatch.setattr(downloader_mod, "verify_source", lambda *a, **k: failed)

    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p")

    assert res.ok is False
    assert res.errors == [Failure(FailureCode.VERIFICATION_FAILED)]
    assert ("b", _MARKER) not in fake_s3.objects
    assert not [k for k in _keys(fake_s3) if k.startswith(_PARTIAL)]


def test_a_failed_image_keeps_partial_state_and_a_rerun_fetches_only_that_image(
    http_server, fake_s3
):
    _script_source(http_server, [[1, 2]])
    http_server.script("/media/2.jpg", Reply(404))

    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p")

    assert res.ok is False
    assert Failure(FailureCode.IMAGES_UPLOAD_FAILED) in res.errors
    assert Failure(FailureCode.VERIFICATION_FAILED) not in res.errors
    assert ("b", _MARKER) not in fake_s3.objects
    assert f"{_PARTIAL}state.json" in _keys(fake_s3)

    http_server.script("/media/2.jpg", Reply(200, _JPEG, _JPEG_HEADERS))
    http_server.received.clear()
    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p")

    assert res.ok is True
    assert http_server.requests_to(_page_path(1)) == []
    assert http_server.requests_to(_PREP) == []
    assert len(http_server.requests_to("/media/2.jpg")) == 1
    assert http_server.requests_to("/media/1.jpg") == []
    assert ("b", _MARKER) in fake_s3.objects


def test_a_failed_labelset_writes_no_marker_even_when_the_source_verifies(http_server, fake_s3):
    _script_source(http_server, [[1]])
    http_server.script("/source/1/labelset/", Reply(500))

    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p")

    assert res.errors == [Failure(FailureCode.LABELSET_FAILED)]
    assert ("b", _MARKER) not in fake_s3.objects
    state = json.loads(fake_s3.objects[("b", f"{_PARTIAL}state.json")])
    assert state["stages"] == ["metadata", "walk", "export", "images"]


def test_two_images_with_the_same_title_are_both_listed(http_server, fake_s3):
    _script_source(http_server, [[1, 2]], titles={1: "same.jpg", 2: "same.jpg"})

    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p")

    assert res.ok is True
    assert _image_list_ids(fake_s3) == [1, 2]
    assert {f"p/s1/images/{i}.jpg" for i in (1, 2)} <= set(_keys(fake_s3))


@pytest.mark.parametrize(
    ("prune", "dry_run", "orphan_kept", "warnings"),
    [
        (True, False, False, []),
        (False, False, True, ["orphan_image_objects:1"]),
        (True, True, True, None),
    ],
    ids=["prune", "keep", "dry-run"],
)
def test_prune_deletes_orphan_objects_before_the_marker(
    http_server, fake_s3, caplog, prune, dry_run, orphan_kept, warnings
):
    caplog.set_level(logging.INFO)
    _script_source(http_server, [[1]])
    fake_s3.put("b", "p/s1/images/99.jpg", b"OLD")

    res = _site_downloader(http_server, fake_s3).download_source(
        1, "b", "p", prune=prune, dry_run=dry_run
    )

    assert res.ok is True
    assert (("b", "p/s1/images/99.jpg") in fake_s3.objects) is orphan_kept
    if dry_run:
        assert ("b", _MARKER) not in fake_s3.objects
        assert any(k.startswith("p/s1/_partial/") for _, k in fake_s3.objects)
    else:
        assert json.loads(fake_s3.objects[("b", _MARKER)])["warnings"] == warnings
    assert any("p/s1/images/99.jpg" in r.getMessage() for r in caplog.records) is dry_run
    if prune and not dry_run:
        assert fake_s3.events.index(("delete", "p/s1/images/99.jpg")) > fake_s3.events.index(
            ("put", "p/s1/images/1.jpg")
        )
        assert fake_s3.events.index(("delete", "p/s1/images/99.jpg")) < fake_s3.events.index(
            ("put", _MARKER)
        )


def test_verify_existing_marks_a_source_that_passes(http_server, fake_s3):
    _script_source(http_server, [[1]])
    fake_s3.put(
        "b", "p/s1/image_list.csv", b"Name,Image Page,Image URL\nimg1.jpg,/image/1/view/,\n"
    )
    fake_s3.put("b", "p/s1/annotations.csv", _ann_csv([("img1.jpg", 1, 1, 7)]).encode())
    fake_s3.put("b", "p/s1/images/1.jpg", b"JPEG1")

    res = _site_downloader(http_server, fake_s3).verify_existing(1, "b", "p")

    assert res.ok is True
    assert res.errors == []
    assert json.loads(fake_s3.objects[("b", _MARKER)])["total_images"] == 1


def test_verify_existing_writes_no_marker_for_a_source_that_fails(http_server, fake_s3):
    _script_source(http_server, [[1]])

    res = _site_downloader(http_server, fake_s3).verify_existing(1, "b", "p")

    assert res.ok is False
    assert res.errors == [
        Failure(FailureCode.ANNOTATIONS_MISSING),
        Failure(FailureCode.IMAGE_LIST_MISSING),
    ]
    assert ("b", _MARKER) not in fake_s3.objects


@pytest.mark.parametrize(
    ("overview", "no_confirmed", "no_images"),
    [
        (_fixture("source_zero_confirmed.html"), True, False),
        (_overview_html(0), False, True),
    ],
    ids=["zero-confirmed", "zero-images"],
)
def test_verify_existing_skips_a_source_without_confirmed_images_or_images(
    http_server, fake_s3, overview, no_confirmed, no_images
):
    http_server.script("/source/1/", Reply(200, overview.encode()))

    res = _site_downloader(http_server, fake_s3).verify_existing(1, "b", "p")

    assert res.ok is True
    assert res.errors == []
    assert res.skipped_no_confirmed is no_confirmed
    assert res.skipped_no_images is no_images
    assert ("b", _MARKER) not in fake_s3.objects


def test_verify_existing_fails_a_source_whose_overview_lists_no_total(http_server, fake_s3):
    http_server.script("/source/1/", Reply(200, b"<html><body>No table</body></html>"))

    res = _site_downloader(http_server, fake_s3).verify_existing(1, "b", "p")

    assert res.ok is False
    assert res.errors == [Failure(FailureCode.OVERVIEW_TOTAL_MISSING)]


def test_verify_existing_reports_a_permission_denied_source_as_inaccessible(http_server, fake_s3):
    http_server.script("/source/1/", Reply(200, _fixture("source_denied.html").encode()))

    res = _site_downloader(http_server, fake_s3).verify_existing(1, "b", "p")

    assert res.ok is False
    assert res.errors == [Failure(FailureCode.SOURCE_INACCESSIBLE, "Permission denied")]
    assert fake_s3.objects == {}


def test_an_overview_total_changed_during_the_walk_redoes_it_against_the_new_total(
    http_server, fake_s3
):
    _script_source(http_server, [[1, 2, 3]])
    http_server.script(
        "/source/1/",
        Reply(200, _overview_html(2).encode()),
        Reply(200, _overview_html(3).encode()),
    )
    http_server.script(_page_path(1), _page_reply([1, 2]), _page_reply([1, 2, 3]))

    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p")

    assert (res.ok, res.errors) == (True, [])
    assert _image_list_ids(fake_s3) == [1, 2, 3]
    assert json.loads(fake_s3.objects[("b", _MARKER)])["total_images"] == 3


def test_a_walk_short_of_the_overview_total_on_every_attempt_is_walked_again_on_the_next_run(
    http_server, fake_s3
):
    _script_source(http_server, [[1, 2]])
    http_server.script("/source/1/", Reply(200, _overview_html(3).encode()))

    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p")

    assert (res.ok, res.errors) == (False, [Failure(FailureCode.WALK_COUNT_MISMATCH, "2!=3")])
    assert http_server.requests_to(_PREP) == []
    assert len(http_server.requests_to(_page_path(1))) == walker_mod._WALK_ATTEMPTS
    assert ("b", "p/s1/image_list.csv") not in fake_s3.objects
    assert ("b", f"{_PARTIAL}walk.json") not in fake_s3.objects
    state = json.loads(fake_s3.objects[("b", f"{_PARTIAL}state.json")])
    assert "walk" not in state["stages"]

    _script_source(http_server, [[1, 2], [3]])
    http_server.received.clear()
    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p")

    assert res.ok is True
    assert len(http_server.requests_to(_page_path(1))) == 2  # the walk's page 1, then the export
    assert len(http_server.requests_to(_page_path(2))) == 1
    assert ("b", _MARKER) in fake_s3.objects


@pytest.mark.parametrize("dry_run", [False, True])
def test_prune_deletes_nothing_when_verification_fails(http_server, fake_s3, monkeypatch, dry_run):
    _script_source(http_server, [[1]])
    failed = Verification(failures=[Failure(FailureCode.IMAGE_OBJECTS_MISSING, "1")])
    monkeypatch.setattr(downloader_mod, "verify_source", lambda *a, **k: failed)
    fake_s3.put("b", "p/s1/images/99.jpg", b"OLD")

    res = _site_downloader(http_server, fake_s3).download_source(
        1, "b", "p", prune=True, dry_run=dry_run
    )

    assert res.errors == [Failure(FailureCode.VERIFICATION_FAILED)]
    assert ("delete", "p/s1/images/99.jpg") not in fake_s3.events
    assert ("b", "p/s1/images/99.jpg") in fake_s3.objects
    assert not [k for _, k in fake_s3.objects if k.startswith("p/s1/_partial/")]
    assert ("b", _MARKER) not in fake_s3.objects


def _overview_counting_two_images(server: ScriptedServer) -> None:
    server.script("/source/1/", Reply(200, _overview_html(2).encode()))


def _image_answering_404(server: ScriptedServer) -> None:
    server.script("/media/1.jpg", Reply(404))


@pytest.mark.parametrize(
    "break_source", [_image_answering_404, _overview_counting_two_images], ids=["404", "walk"]
)
def test_prune_deletes_nothing_when_a_stage_before_verification_fails(
    http_server, fake_s3, break_source
):
    _script_source(http_server, [[1]])
    break_source(http_server)
    fake_s3.put("b", "p/s1/images/99.jpg", b"OLD")

    res = _site_downloader(http_server, fake_s3).download_source(1, "b", "p", prune=True)

    assert res.ok is False
    assert ("b", "p/s1/images/99.jpg") in fake_s3.objects
    assert not [k for op, k in fake_s3.events if op == "delete" and "/images/" in k]
    assert ("b", _MARKER) not in fake_s3.objects


_POOL_BUCKET = "mermaid-ic-datasets"


def _pooled(fake_s3, *image_ids: int) -> None:
    for image_id in image_ids:
        fake_s3.put(_POOL_BUCKET, f"images/coralnet/s1/{image_id}~0a1b2c3d.png", b"PNG")


def _store_one_image_source(fake_s3, *, image: bool) -> None:
    fake_s3.put(
        "b", "p/s1/image_list.csv", b"Name,Image Page,Image URL\nimg1.jpg,/image/1/view/,\n"
    )
    fake_s3.put("b", "p/s1/annotations.csv", _ann_csv([("img1.jpg", 1, 1, 7)]).encode())
    if image:
        fake_s3.put("b", "p/s1/images/1.jpg", b"JPEG1")


def test_verify_existing_marks_a_source_whose_image_is_only_in_the_pool(http_server, fake_s3):
    _script_source(http_server, [[1]])
    _store_one_image_source(fake_s3, image=False)
    _pooled(fake_s3, 1)

    res = _site_downloader(http_server, fake_s3).verify_existing(1, "b", "p")

    assert res.ok is True
    marker = json.loads(fake_s3.objects[("b", _MARKER)])
    assert marker["pooled_images"] == 1


def test_a_download_skips_the_pooled_image_and_lists_the_pool_once(http_server, fake_s3):
    _script_source(http_server, [[1, 2]])
    _pooled(fake_s3, 1)
    dl = _site_downloader(http_server, fake_s3)

    with patch.object(
        downloader_mod.s3_io, "pooled_image_ids", wraps=downloader_mod.s3_io.pooled_image_ids
    ) as listing:
        res = dl.download_source(1, bucket_name="b", s3_prefix="p")
        dl.verify_existing(1, "b", "p")

    assert (res.ok, res.errors) == (True, [])
    assert http_server.requests_to("/image/1/view/") == []
    assert http_server.requests_to("/media/1.jpg") == []
    assert len(http_server.requests_to("/image/2/view/")) == 1
    assert ("b", "p/s1/images/1.jpg") not in fake_s3.objects
    marker = json.loads(fake_s3.objects[("b", _MARKER)])
    assert marker["pooled_images"] == 1
    assert listing.call_count == 1


def _pool_listing_fails_for_source_1() -> ClientError:
    return ClientError({"Error": {"Code": "AccessDenied", "Message": "m"}}, "ListObjectsV2")


def test_a_pool_listing_failure_on_verify_existing_is_a_pool_listing_failure(http_server, fake_s3):
    _script_source(http_server, [[1]])
    _store_one_image_source(fake_s3, image=False)
    dl = _site_downloader(http_server, fake_s3)

    with patch.object(
        downloader_mod.s3_io, "pooled_image_ids", side_effect=_pool_listing_fails_for_source_1()
    ):
        res = dl.verify_existing(1, "b", "p")

    assert (res.ok, res.errors) == (False, [Failure(FailureCode.POOL_LISTING_FAILED)])
    assert ("b", _MARKER) not in fake_s3.objects


def test_pool_listing_failures_never_trip_the_circuit_breaker(http_server, fake_s3):
    count = CIRCUIT_BREAKER_THRESHOLD + 2
    for sid in range(1, count + 1):
        http_server.script(f"/source/{sid}/", Reply(200, _overview_html(3, 3).encode()))
    dl = _site_downloader(http_server, fake_s3)

    with patch.object(
        downloader_mod.s3_io, "pooled_image_ids", side_effect=_pool_listing_fails_for_source_1()
    ):
        outcome = run_batch_download(
            list(range(1, count + 1)),
            downloader=dl,
            bucket="b",
            s3_prefix="p",
            s3_client=fake_s3,
            breaker_cooldown_s=0,
        )

    assert outcome.stopped is None
    assert sorted(outcome.results) == list(range(1, count + 1))
    assert all(
        r.errors == [Failure(FailureCode.POOL_LISTING_FAILED)] for r in outcome.results.values()
    )


def _skipping(http_server, fake_s3, ids: dict[int, frozenset[int]]) -> CoralNetDownloader:
    dl = _site_downloader(http_server, fake_s3)
    dl.skip, dl.skip_reason = ids, "404 on CoralNet"
    return dl


def test_verify_existing_marks_a_source_and_records_its_skipped_image(http_server, fake_s3):
    _script_source(http_server, [[1]])
    _store_one_image_source(fake_s3, image=False)

    res = _skipping(http_server, fake_s3, {1: frozenset({1})}).verify_existing(1, "b", "p")

    assert res.ok is True
    marker = json.loads(fake_s3.objects[("b", _MARKER)])
    assert marker["skipped_image_ids"] == [1]
    assert marker["skip_reason"] == "404 on CoralNet"
    assert marker["skipped_images"] == 1


def test_a_marker_without_a_skipped_image_records_no_skip(http_server, fake_s3):
    _script_source(http_server, [[1]])
    _store_one_image_source(fake_s3, image=True)

    res = _skipping(http_server, fake_s3, {1: frozenset({1})}).verify_existing(1, "b", "p")

    assert res.ok is True
    marker = json.loads(fake_s3.objects[("b", _MARKER)])
    assert "skipped_image_ids" not in marker
    assert "skip_reason" not in marker


def test_a_download_does_not_fetch_the_skipped_image_and_records_it(http_server, fake_s3):
    _script_source(http_server, [[1, 2]])
    dl = _skipping(http_server, fake_s3, {1: frozenset({1})})

    res = dl.download_source(1, bucket_name="b", s3_prefix="p")

    assert (res.ok, res.errors) == (True, [])
    assert http_server.requests_to("/image/1/view/") == []
    assert len(http_server.requests_to("/image/2/view/")) == 1
    marker = json.loads(fake_s3.objects[("b", _MARKER)])
    assert marker["skipped_image_ids"] == [1]


def test_skip_without_a_reason_is_refused():
    with pytest.raises(ValueError, match="skip_reason"):
        CoralNetDownloader("u", "p", skip={1: frozenset({1})})
