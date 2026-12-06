"""Dataclasses returned by CoralNet scraping, and the failure codes they carry."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class FailureCode(StrEnum):
    """Why a source failed; the value is the code written into logs and run reports."""

    LOGIN_FAILED = "login_failed"
    OVERVIEW_FORBIDDEN = "overview_forbidden"
    OVERVIEW_FETCH_FAILED = "overview_fetch_failed"
    OVERVIEW_TOTAL_MISSING = "overview_total_missing"
    SOURCE_INACCESSIBLE = "source_inaccessible"
    METADATA_DOWNLOAD_FAILED = "metadata_download_failed"
    LABELSET_FAILED = "labelset_failed"
    IMAGE_LIST_FAILED = "image_list_failed"
    WALK_COUNT_MISMATCH = "walk_count_mismatch"
    ANNOTATIONS_FAILED = "annotations_failed"
    EXPORT_EMPTY = "export_empty"
    IMAGES_MISSING_URL = "images_missing_url"
    IMAGES_UPLOAD_FAILED = "images_upload_failed"
    IMAGES_OUTAGE = "images_outage"
    VERIFICATION_FAILED = "verification_failed"
    SOURCE_RAISED = "source_raised"
    ANNOTATIONS_MISSING = "annotations_missing"
    IMAGE_LIST_MISSING = "image_list_missing"
    IMAGE_LIST_BAD_IDS = "image_list_bad_ids"
    IMAGE_LIST_COUNT = "image_list_count"
    ANNOTATIONS_BAD_COLUMNS = "annotations_bad_columns"
    ANNOTATIONS_NULL_NAME = "annotations_null_name"
    ANNOTATIONS_NAME_NOT_IN_LIST = "annotations_name_not_in_list"
    IMAGE_OBJECTS_MISSING = "image_objects_missing"
    SKIP_NOT_LISTED = "skip_not_listed"
    POOL_LISTING_FAILED = "pool_listing_failed"

    @property
    def is_outage(self) -> bool:
        """Whether the code signals a CoralNet outage, which counts toward the circuit breaker."""
        return self in _BREAKER_CODES


_BREAKER_CODES = frozenset(
    {
        FailureCode.LOGIN_FAILED,
        FailureCode.OVERVIEW_FORBIDDEN,
        FailureCode.OVERVIEW_FETCH_FAILED,
        FailureCode.OVERVIEW_TOTAL_MISSING,
        FailureCode.IMAGE_LIST_FAILED,
        FailureCode.ANNOTATIONS_FAILED,
        FailureCode.IMAGES_OUTAGE,
        FailureCode.SOURCE_RAISED,
    }
)


@dataclass(frozen=True)
class Failure:
    """One failure of a source: its code and an optional detail such as a count or reason.

    Attributes:
        code: The kind of failure.
        detail: Text that follows the code after a colon; empty for none.
    """

    code: FailureCode
    detail: str = ""

    def __str__(self) -> str:
        """Return ``code``, or ``code:detail`` when there is a detail."""
        return f"{self.code}:{self.detail}" if self.detail else str(self.code)


IMAGE_FAILURE_ATTR: dict[FailureCode, str] = {
    FailureCode.IMAGES_MISSING_URL: "missing_url",
    FailureCode.IMAGES_UPLOAD_FAILED: "upload_failed",
    FailureCode.IMAGES_OUTAGE: "skipped",
}


@dataclass(frozen=True)
class ImageFailures:
    """Image failures of one source, by kind.

    Attributes:
        missing_url: Images whose page gave no ``Image URL``.
        upload_failed: Images whose upload reported failure or whose worker raised.
        skipped: Images not attempted because the stage stopped after a run of failures.
    """

    missing_url: int = 0
    upload_failed: int = 0
    skipped: int = 0

    def count(self, code: FailureCode) -> int:
        """Return the number of images failed with the image failure ``code``."""
        return int(getattr(self, IMAGE_FAILURE_ATTR[code]))

    def failures(self) -> list[Failure]:
        """Return one failure per kind with a non-zero count, in :data:`IMAGE_FAILURE_ATTR` order."""
        return [Failure(code) for code in IMAGE_FAILURE_ATTR if self.count(code) > 0]


@dataclass
class DownloadResult:
    """Outcome of downloading one CoralNet source.

    Attributes:
        ok: Whether the source was handled without a failure.
        skipped_no_confirmed: The source has no confirmed images on the website.
        skipped_no_images: The source has no images on the website.
        errors: Failures collected during the download.
        image_failures: Counts of failed images, by kind.
    """

    ok: bool
    skipped_no_confirmed: bool = False
    skipped_no_images: bool = False
    errors: list[Failure] = field(default_factory=list)
    image_failures: ImageFailures = field(default_factory=ImageFailures)
