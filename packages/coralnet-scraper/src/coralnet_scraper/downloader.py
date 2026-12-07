"""Download CoralNet sources to S3, resuming the stages a previous run finished."""

from __future__ import annotations

import importlib.metadata
import logging
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any, TypeVar

import boto3
import pandas as pd
import requests
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

from coralnet_scraper import s3_io
from coralnet_scraper.config import (
    DEFAULT_PREFIX,
    get_export_workers,
    get_requests_per_second,
    get_scraper_workers,
    validate_requests_per_second,
    validate_workers,
)
from coralnet_scraper.errors import ExportEmpty, WalkCountMismatch
from coralnet_scraper.exporter import AnnotationExporter, _upload_csv
from coralnet_scraper.images import ImageFetcher
from coralnet_scraper.models import DownloadResult, Failure, FailureCode, ImageFailures
from coralnet_scraper.parsers import (
    classifier_plot_data_from_source_html,
    parse_image_status_counts,
    parse_labelset,
    parse_points_per_image,
    parse_source_access,
    parse_total_images_from_source_html,
)
from coralnet_scraper.progress import SourceProgress, Stage
from coralnet_scraper.session import _PAGE_GET_TIMEOUT, CoralNetSession
from coralnet_scraper.verify import Verification, orphan_image_keys, verify_source
from coralnet_scraper.walker import ImageRef, SourceWalker

logger = logging.getLogger(__name__)

_SOURCE_INACCESSIBLE_STATUS = 404  # a missing source overview; a 403 is a block, not the source
_SCRAPER_VERSION = importlib.metadata.version("coralnet-scraper")

_T = TypeVar("_T")


def _image_list_frame(refs: list[ImageRef]) -> pd.DataFrame:
    """Return the ``image_list.csv`` frame of the walk; ``Image URL`` stays empty."""
    return pd.DataFrame(
        {
            "Name": [r.name for r in refs],
            "Image Page": [r.view_path for r in refs],
            "Image URL": pd.NA,
        }
    )


class CoralNetDownloader:
    """Download CoralNet source artifacts using ``requests`` and upload to S3.

    The work is split across :attr:`auth` (login and sessions), :attr:`walker` (the browse
    walk), :attr:`exporter` (annotations) and :attr:`images`; this class runs the stages.
    """

    def __init__(
        self,
        username: str,
        password: str,
        *,
        max_workers: int | None = None,
        export_workers: int | None = None,
        requests_per_second: float | None = None,
        s3: Any | None = None,
        skip: Mapping[int, frozenset[int]] | None = None,
        skip_reason: str = "",
    ) -> None:
        """Create the client and its HTTP and S3 sessions; no network call is made.

        Args:
            username: CoralNet account name.
            password: CoralNet account password.
            max_workers: Concurrent image download workers; ``None`` reads the environment
                or falls back to the CPU-based default.
            export_workers: Concurrent page exports of a paginated export; ``None`` reads the
                environment or falls back to 3.
            requests_per_second: Rate limit shared by every CoralNet session; ``None`` reads
                the environment, where unset means no limit.
            s3: S3 client every component writes with; ``None`` builds the boto3 client.
            skip: Image ids per source id, named as unfetchable from CoralNet. They are not
                downloaded, and a source passes verification without their objects; its marker
                records them with ``skip_reason``.
            skip_reason: Why the ``skip`` images cannot be fetched; required with ``skip``.

        Raises:
            ValueError: If a worker count is not an integer of at least 1, the rate is
                not a positive number, or ``skip`` is given without ``skip_reason``.
        """
        if skip and not skip_reason.strip():
            raise ValueError("skip needs a skip_reason")
        self.max_workers = (
            validate_workers(max_workers) if max_workers is not None else get_scraper_workers()
        )
        self.export_workers = (
            validate_workers(export_workers) if export_workers is not None else get_export_workers()
        )
        self.requests_per_second = (
            validate_requests_per_second(requests_per_second)
            if requests_per_second is not None
            else get_requests_per_second()
        )
        self.auth = CoralNetSession(
            username,
            password,
            max_workers=self.max_workers,
            requests_per_second=self.requests_per_second,
        )
        self.s3: Any = (
            s3
            if s3 is not None
            else boto3.client("s3", config=BotoConfig(max_pool_connections=self.max_workers + 4))
        )
        self._pool_cache: dict[int, frozenset[int]] = {}
        self.skip: Mapping[int, frozenset[int]] = dict(skip or {})
        self.skip_reason = skip_reason
        self.exporter = AnnotationExporter(self.auth, self.s3, export_workers=self.export_workers)
        self.walker = SourceWalker(self.auth, self.s3)
        self.images = ImageFetcher(self.auth, self.s3, max_workers=self.max_workers)

    @property
    def session(self) -> requests.Session:
        """The main logged-in CoralNet session."""
        return self.auth.session

    @property
    def logged_in(self) -> bool:
        """Whether the main session has logged in."""
        return self.auth.logged_in

    def login(self) -> bool:
        """Log the main session in to CoralNet; see :meth:`CoralNetSession.login`."""
        return self.auth.login()

    def transport_stats(self) -> dict[str, Any]:
        """Return the request accounting of every session of this client."""
        return self.auth.transport_stats()

    def fetch_total_images(self, source_id: int) -> int | None:
        """Return the image count on the source's overview page, or None when it lists none."""
        return self.auth.fetch_total_images(source_id)

    _META_KEYS = ("x", "y", "nimages", "date", "traintime", "pk")
    _META_COLS = ("Classifier nbr", "Accuracy", "Trained on", "Date", "Traintime", "Global id")

    def download_metadata(
        self,
        source_id: int,
        bucket_name: str,
        s3_prefix: str = DEFAULT_PREFIX,
        *,
        overview_html: str | None = None,
    ) -> None:
        """Upload the source's classifier history as ``metadata.csv``.

        Args:
            source_id: CoralNet source id.
            bucket_name: Destination S3 bucket.
            s3_prefix: Destination key prefix.
            overview_html: Already-fetched overview page; fetched when ``None``.

        Raises:
            Exception: If the overview fetch, parse or upload fails.
        """
        html = (
            overview_html
            if overview_html is not None
            else self.auth.source_overview_html(source_id)
        )
        total_images = parse_total_images_from_source_html(html)
        if total_images:
            logger.info("Total images (website): %s", total_images)

        classifier_data = classifier_plot_data_from_source_html(html)
        if not classifier_data:
            logger.warning("No classifier metadata found for source %s", source_id)
            return

        meta_df = pd.DataFrame(
            [[pt.get(k) for k in self._META_KEYS] for pt in classifier_data],
            columns=list(self._META_COLS),
        )
        key = s3_io.object_key_metadata_csv(s3_prefix, source_id)
        _upload_csv(self.s3, bucket_name, key, meta_df)
        logger.info("Metadata saved s3://%s/%s", bucket_name, key)

    def download_labelset(
        self, source_id: int, bucket_name: str, s3_prefix: str = DEFAULT_PREFIX
    ) -> None:
        """Upload the source's labelset as ``labelset.csv``; a source with no labels uploads none.

        Args:
            source_id: CoralNet source id.
            bucket_name: Destination S3 bucket.
            s3_prefix: Destination key prefix.

        Raises:
            Exception: If the page fetch fails, the page has no label table, or the upload fails.
        """
        url = f"{self.auth.CORALNET_URL}/source/{source_id}/labelset/"
        response = self.session.get(url, timeout=_PAGE_GET_TIMEOUT)
        response.raise_for_status()
        labels = parse_labelset(response.text)
        if not labels:
            logger.warning("No labels found in labelset for source %s", source_id)
            return
        labelset_df = pd.DataFrame(
            {
                "Label ID": [label.label_id for label in labels],
                "Name": [label.name for label in labels],
                "Short Code": [label.short_code for label in labels],
            }
        )
        key = s3_io.object_key_labelset_csv(s3_prefix, source_id)
        _upload_csv(self.s3, bucket_name, key, labelset_df)
        logger.info("Labelset saved s3://%s/%s", bucket_name, key)

    def _pooled_ids(self, source_id: int) -> frozenset[int]:
        """Return the image ids the dataset pool holds for the source, listed once per run.

        Raises:
            botocore.exceptions.ClientError: If the pool listing fails; nothing is cached.
        """
        if source_id not in self._pool_cache:
            self._pool_cache[source_id] = s3_io.pooled_image_ids(self.s3, source_id)
        return self._pool_cache[source_id]

    def _pool_listing_failure(self, source_id: int) -> Failure | None:
        """List the source's pool images ahead of any work; return the failure when that fails."""
        try:
            self._pooled_ids(source_id)
        except ClientError:
            logger.exception("Source %s: could not list the dataset pool", source_id)
            return Failure(FailureCode.POOL_LISTING_FAILED)
        return None

    def _skipped_ids(self, source_id: int) -> frozenset[int]:
        """Return the image ids named as unfetchable for the source; empty when none."""
        return self.skip.get(source_id, frozenset())

    def _mark_complete(
        self, source_id: int, bucket_name: str, s3_prefix: str, verification: Verification
    ) -> None:
        """Write the source's ``_complete.json``, then delete its ``_partial/``."""
        stats = dict(verification.stats)
        marker: dict[str, Any] = {
            "source_id": source_id,
            "scraper_version": _SCRAPER_VERSION,
            "completed_at": datetime.now(UTC).isoformat(),
            s3_io.MARKER_TOTAL_IMAGES_KEY: stats.pop(s3_io.MARKER_TOTAL_IMAGES_KEY),
            **stats,
            "warnings": verification.warnings,
        }
        if verification.skipped:
            marker[s3_io.MARKER_SKIPPED_IDS_KEY] = sorted(verification.skipped)
            marker[s3_io.MARKER_SKIP_REASON_KEY] = self.skip_reason
        key = s3_io.object_key_complete_marker(s3_prefix, source_id)
        s3_io.write_json_s3(self.s3, bucket_name, key, marker)
        s3_io.delete_prefix(self.s3, bucket_name, s3_io.partial_prefix(s3_prefix, source_id))
        logger.info("Source %s complete: s3://%s/%s", source_id, bucket_name, key)

    def _prune_orphans(
        self, source_id: int, bucket_name: str, s3_prefix: str, *, dry_run: bool = False
    ) -> int:
        """Delete the source's image objects that its image list lacks; return how many.

        With ``dry_run`` it logs each orphan key and deletes nothing.
        """
        keys = orphan_image_keys(self.s3, bucket_name, s3_prefix, source_id)
        if dry_run:
            for key in keys:
                logger.info("Source %s: would prune orphan image object %s", source_id, key)
            return 0
        s3_io.delete_keys(self.s3, bucket_name, keys)
        if keys:
            logger.info("Source %s: pruned %d orphan image objects", source_id, len(keys))
        return len(keys)

    def _read_overview(self, source_id: int) -> tuple[str, int] | DownloadResult:
        """Fetch the source overview and decide whether the source should proceed.

        Returns:
            ``(overview_html, total_images)`` for a source to process; otherwise the terminal
            result: ``overview_forbidden``, ``source_inaccessible`` (HTTP 404 or a private
            source), ``overview_fetch_failed`` or ``overview_total_missing`` as failures, and
            ``ok`` with a skip flag for a source with no confirmed images or no images.
        """
        try:
            overview_html = self.auth.source_overview_html(source_id)
        except Exception as e:  # noqa: BLE001
            response = e.response if isinstance(e, requests.HTTPError) else None
            status = response.status_code if response is not None else None
            if status == 403:
                return DownloadResult(False, errors=[Failure(FailureCode.OVERVIEW_FORBIDDEN)])
            if status == _SOURCE_INACCESSIBLE_STATUS:
                return DownloadResult(
                    False, errors=[Failure(FailureCode.SOURCE_INACCESSIBLE, f"HTTP {status}")]
                )
            logger.exception("Source %s: overview fetch failed", source_id)
            return DownloadResult(
                False,
                errors=[Failure(FailureCode.OVERVIEW_FETCH_FAILED, f"{type(e).__name__}: {e}")],
            )
        accessible, reason = parse_source_access(overview_html)
        if not accessible:
            logger.error("Source %s not accessible: %s", source_id, reason)
            return DownloadResult(
                False, errors=[Failure(FailureCode.SOURCE_INACCESSIBLE, reason or "")]
            )
        counts = parse_image_status_counts(overview_html)
        if counts.confirmed == 0:
            logger.info("Source %s has zero confirmed images on website; skipping", source_id)
            return DownloadResult(ok=True, skipped_no_confirmed=True)
        if counts.total_images is None:
            logger.error("Source %s: overview lists no image count", source_id)
            return DownloadResult(False, errors=[Failure(FailureCode.OVERVIEW_TOTAL_MISSING)])
        if counts.total_images == 0:
            logger.info("Source %s reports zero images; skipping", source_id)
            return DownloadResult(ok=True, skipped_no_images=True)
        return overview_html, counts.total_images

    def verify_existing(self, source_id: int, bucket_name: str, s3_prefix: str) -> DownloadResult:
        """Verify a source already on S3 against CoralNet's live image count.

        The overview supplies both the status counts and the total. A source that passes
        gets its completion marker; nothing is downloaded. A source with no confirmed images
        or no images is skipped, and a skip writes no marker.

        Args:
            source_id: CoralNet source id.
            bucket_name: Bucket holding the source.
            s3_prefix: Key prefix of the scrape.

        Returns:
            ``ok`` with a skip flag for a skipped source; ``ok`` for a source that passed;
            otherwise the verification failures, or the overview failures
            (``overview_forbidden``, ``source_inaccessible`` with the reason for a private or
            missing source, ``overview_fetch_failed``, ``overview_total_missing``), in
            ``errors``. A failed overview fetch is a failure, not an exception.
        """
        overview = self._read_overview(source_id)
        if isinstance(overview, DownloadResult):
            return overview
        _, total_images = overview
        if (failure := self._pool_listing_failure(source_id)) is not None:
            return DownloadResult(False, errors=[failure])
        verification = verify_source(
            self.s3,
            bucket_name,
            s3_prefix,
            source_id,
            expected_total=total_images,
            pooled=self._pooled_ids(source_id),
            skipped=self._skipped_ids(source_id),
        )
        if not verification.ok:
            return DownloadResult(False, errors=verification.failures)
        self._mark_complete(source_id, bucket_name, s3_prefix, verification)
        return DownloadResult(True)

    def download_source(
        self,
        source_id: int,
        bucket_name: str,
        s3_prefix: str = DEFAULT_PREFIX,
        *,
        prune: bool = False,
        dry_run: bool = False,
    ) -> DownloadResult:
        """Download one source's artifacts to S3, resuming the stages a previous run finished.

        Logs in when needed, then runs metadata, labelset, the browse walk (and
        ``image_list.csv``), the annotation export and the images, recording each finished
        stage in ``_partial/state.json``. Then the source is verified; only when every step
        succeeded and verification passes is ``_complete.json`` written and ``_partial/``
        deleted. Sources with no confirmed images or no images write nothing.

        Args:
            source_id: CoralNet source id.
            bucket_name: Destination S3 bucket.
            s3_prefix: Destination key prefix.
            prune: Delete image objects the verified image list lacks, before the marker.
            dry_run: With ``prune``, log those objects and delete none. A source that verifies
                gets no marker and keeps ``_partial/``.

        Returns:
            The outcome, with failures in ``errors`` and per-kind image counts in
            ``image_failures``. A login failure or a failed overview (``overview_forbidden``,
            ``source_inaccessible``, ``overview_fetch_failed``, ``overview_total_missing``) or
            a failed dataset-pool listing (``pool_listing_failed``) ends the download before any
            stage. A failed walk or annotations export ends the download, as does
            a walk whose image count differs from the overview's
            (``walk_count_mismatch:<found>!=<total>``; the next run walks again). A failed
            verification adds ``verification_failed`` and discards ``_partial/``.
        """
        sid = source_id
        logger.info("Downloading CoralNet source %s", sid)
        if not self.logged_in and not self.login():
            return DownloadResult(False, errors=[Failure(FailureCode.LOGIN_FAILED)])
        overview = self._read_overview(sid)
        if isinstance(overview, DownloadResult):
            return overview
        overview_html, total_images = overview
        if (failure := self._pool_listing_failure(sid)) is not None:
            return DownloadResult(False, errors=[failure])
        return self._download_stages(
            sid,
            bucket_name,
            s3_prefix,
            overview_html,
            total_images,
            prune=prune,
            dry_run=dry_run,
        )

    def _download_details(
        self,
        source_id: int,
        bucket_name: str,
        s3_prefix: str,
        overview_html: str,
        progress: SourceProgress,
    ) -> list[Failure]:
        """Run the metadata and labelset stages not yet done; return their failures."""
        stages: list[tuple[Stage, FailureCode, Callable[[], None]]] = [
            (
                Stage.METADATA,
                FailureCode.METADATA_DOWNLOAD_FAILED,
                lambda: self.download_metadata(
                    source_id, bucket_name, s3_prefix, overview_html=overview_html
                ),
            ),
            (
                Stage.LABELSET,
                FailureCode.LABELSET_FAILED,
                lambda: self.download_labelset(source_id, bucket_name, s3_prefix),
            ),
        ]
        errs = []
        for stage, code, run in stages:
            if progress.is_done(stage):
                continue
            result = self._run_stage(source_id, code, run)
            if isinstance(result, Failure):
                errs.append(result)
            else:
                progress.finish(stage)
        return errs

    def _run_stage(self, source_id: int, code: FailureCode, run: Callable[[], _T]) -> _T | Failure:
        """Return what ``run`` returns, or the failure it raised, logged once.

        An empty export and a walk count mismatch keep their own codes; any other exception
        becomes ``code``.
        """
        try:
            return run()
        except ExportEmpty:
            logger.warning("Source %s: empty export", source_id)
            return Failure(FailureCode.EXPORT_EMPTY)
        except WalkCountMismatch as e:
            failure = Failure(FailureCode.WALK_COUNT_MISMATCH, f"{e.found}!={e.expected}")
            logger.error("Source %s: %s", source_id, failure)
            return failure
        except Exception:
            logger.exception("Source %s: %s", source_id, code)
            return Failure(code)

    def _walk_and_list(
        self,
        source_id: int,
        bucket_name: str,
        s3_prefix: str,
        progress: SourceProgress,
    ) -> list[ImageRef]:
        """Return the walk's images, uploading ``image_list.csv`` unless the walk stage is done.

        A walk that ended on a changed overview count resets ``progress`` to that count.

        Raises:
            WalkCountMismatch: If the last walk attempt found other than the overview's count
                of images; ``_partial/walk.json`` is deleted so the next run walks again.
        """
        refs = self.walker.walk_source(source_id, bucket_name, s3_prefix, progress=progress)
        if not progress.is_done(Stage.WALK):
            list_key = s3_io.object_key_image_list_csv(s3_prefix, source_id)
            _upload_csv(self.s3, bucket_name, list_key, _image_list_frame(refs))
            logger.info("Image list CSV s3://%s/%s", bucket_name, list_key)
            progress.finish(Stage.WALK)
        return refs

    def _download_stages(
        self,
        source_id: int,
        bucket_name: str,
        s3_prefix: str,
        overview_html: str,
        total_images: int,
        *,
        prune: bool,
        dry_run: bool,
    ) -> DownloadResult:
        """Run the stages of a source with images, then verify it and write its marker.

        A walk whose last attempt finds other than the overview's count of images ends the
        download with ``walk_count_mismatch:<found>!=<total>`` before the export; the walk is
        not recorded.
        """
        sid = source_id
        progress = SourceProgress.load(self.s3, bucket_name, s3_prefix, sid, total_images)
        errs = self._download_details(sid, bucket_name, s3_prefix, overview_html, progress)
        refs = self._run_stage(
            sid,
            FailureCode.IMAGE_LIST_FAILED,
            lambda: self._walk_and_list(sid, bucket_name, s3_prefix, progress),
        )
        if isinstance(refs, Failure):
            return DownloadResult(False, errors=[*errs, refs])
        total_images = progress.total_images
        if not progress.is_done(Stage.EXPORT):
            exported = self._run_stage(
                sid,
                FailureCode.ANNOTATIONS_FAILED,
                lambda: self.exporter.download_annotations(
                    sid,
                    bucket_name,
                    s3_prefix,
                    refs=refs,
                    total_images=total_images,
                    points_per_image=parse_points_per_image(overview_html),
                ),
            )
            if isinstance(exported, Failure):
                return DownloadResult(False, errors=[*errs, exported])
            progress.finish(Stage.EXPORT)
        image_failures = ImageFailures()
        if not progress.is_done(Stage.IMAGES):
            image_failures = self.images.download_missing_images(
                refs,
                sid,
                bucket_name,
                s3_prefix,
                pooled=self._pooled_ids(sid),
                skipped=self._skipped_ids(sid),
            )
            errs += image_failures.failures()
            if image_failures == ImageFailures():
                progress.finish(Stage.IMAGES)
        if errs:
            return DownloadResult(ok=False, errors=errs, image_failures=image_failures)
        failure = self._verify_and_mark(sid, bucket_name, s3_prefix, total_images, prune, dry_run)
        errs = [failure] if failure is not None else []
        return DownloadResult(ok=not errs, errors=errs, image_failures=image_failures)

    def _verify_and_mark(
        self,
        source_id: int,
        bucket_name: str,
        s3_prefix: str,
        total_images: int,
        prune: bool,
        dry_run: bool,
    ) -> Failure | None:
        """Verify the source and write its marker when it passes.

        With ``prune`` the orphan image objects go first (only logged under ``dry_run``).
        Under ``dry_run`` a passing source gets no marker and keeps ``_partial/``.

        Returns:
            ``verification_failed`` after discarding ``_partial/`` when verification fails,
            else None.
        """
        verification = verify_source(
            self.s3,
            bucket_name,
            s3_prefix,
            source_id,
            expected_total=total_images,
            pooled=self._pooled_ids(source_id),
            skipped=self._skipped_ids(source_id),
        )
        if (
            verification.ok
            and prune
            and self._prune_orphans(source_id, bucket_name, s3_prefix, dry_run=dry_run)
        ):
            verification = verify_source(
                self.s3,
                bucket_name,
                s3_prefix,
                source_id,
                expected_total=total_images,
                pooled=self._pooled_ids(source_id),
                skipped=self._skipped_ids(source_id),
            )
        if not verification.ok:
            logger.error(
                "Source %s failed verification: %s",
                source_id,
                ", ".join(map(str, verification.failures)),
            )
            s3_io.delete_prefix(self.s3, bucket_name, s3_io.partial_prefix(s3_prefix, source_id))
            return Failure(FailureCode.VERIFICATION_FAILED)
        if dry_run:
            logger.info("Source %s verified but left unmarked because of the dry run", source_id)
            return None
        self._mark_complete(source_id, bucket_name, s3_prefix, verification)
        return None
