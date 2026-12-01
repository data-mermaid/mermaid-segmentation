"""Offline tests for the scraper's result models."""

from __future__ import annotations

import pytest

from coralnet_scraper.models import Failure, FailureCode, ImageFailures

_OUTAGE_CODES = {
    "login_failed",
    "overview_forbidden",
    "overview_fetch_failed",
    "overview_total_missing",
    "image_list_failed",
    "annotations_failed",
    "images_outage",
    "source_raised",
}


@pytest.mark.parametrize("code", list(FailureCode), ids=str)
def test_failure_code_is_an_outage_only_for_the_outage_codes(code):
    assert code.is_outage is (code.value in _OUTAGE_CODES)


@pytest.mark.parametrize(
    ("failure", "text"),
    [
        (Failure(FailureCode.LOGIN_FAILED), "login_failed"),
        (Failure(FailureCode.WALK_COUNT_MISMATCH, "5!=6"), "walk_count_mismatch:5!=6"),
    ],
    ids=["code-alone", "code-and-detail"],
)
def test_failure_reads_as_its_code_then_its_detail(failure, text):
    assert str(failure) == text


@pytest.mark.parametrize(
    ("failures", "expected"),
    [
        (
            ImageFailures(missing_url=2, upload_failed=0, skipped=1),
            [Failure(FailureCode.IMAGES_MISSING_URL), Failure(FailureCode.IMAGES_OUTAGE)],
        ),
        (ImageFailures(), []),
    ],
    ids=["missing-url-and-outage", "none"],
)
def test_image_failures_name_one_failure_per_kind_that_occurred(failures, expected):
    assert failures.failures() == expected
