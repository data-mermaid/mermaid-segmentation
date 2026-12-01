"""The saved progress of one source's download, kept in its ``_partial/state.json``."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from coralnet_scraper import s3_io

logger = logging.getLogger(__name__)

_STATE_FILE = "state.json"


class Stage(StrEnum):
    """A stage of a source's download; the value is the name stored in ``state.json``."""

    METADATA = "metadata"
    LABELSET = "labelset"
    WALK = "walk"
    EXPORT = "export"
    IMAGES = "images"


class SourceProgress:
    """The overview count and finished stages of a source's partial download.

    Bound to one source's ``_partial/``; every change is saved to ``state.json``.
    """

    def __init__(
        self,
        s3: Any,
        bucket: str,
        s3_prefix: str,
        source_id: int,
        total_images: int,
        stages: list[str],
    ) -> None:
        """Bind the progress to a source; nothing is read or written."""
        self._s3 = s3
        self._bucket = bucket
        self._s3_prefix = s3_prefix
        self._source_id = source_id
        self._total_images = total_images
        self._stages = stages

    @classmethod
    def load(
        cls, s3: Any, bucket: str, s3_prefix: str, source_id: int, total_images: int
    ) -> SourceProgress:
        """Return the source's saved progress, or a fresh one when it cannot be continued.

        Saved progress recorded for another overview total is discarded with the rest of
        ``_partial/``: a changed source cannot be stitched.

        Args:
            s3: S3 client holding the source's ``_partial/``.
            bucket: Bucket holding the source's ``_partial/``.
            s3_prefix: Key prefix of the scrape.
            source_id: CoralNet source id.
            total_images: Image count of the overview now.
        """
        key = s3_io.partial_key(s3_prefix, source_id, _STATE_FILE)
        state = s3_io.read_json_s3(s3, bucket, key)
        if state is not None and state["total_images"] == total_images:
            return cls(s3, bucket, s3_prefix, source_id, total_images, list(state["stages"]))
        if state is not None:
            logger.warning(
                "Source %s: CoralNet lists %d images, %d when the partial download began; "
                "starting over",
                source_id,
                total_images,
                state["total_images"],
            )
        progress = cls(s3, bucket, s3_prefix, source_id, total_images, [])
        progress.reset(total_images)
        return progress

    @property
    def total_images(self) -> int:
        """The overview's image count the saved work belongs to."""
        return self._total_images

    def reset(self, total_images: int) -> None:
        """Delete the source's ``_partial/`` and save a state with no stage done."""
        s3_io.delete_prefix(
            self._s3, self._bucket, s3_io.partial_prefix(self._s3_prefix, self._source_id)
        )
        self._total_images = total_images
        self._stages = []
        self._save()

    def is_done(self, stage: Stage) -> bool:
        """Return whether ``stage`` is recorded as done."""
        return stage in self._stages

    def finish(self, stage: Stage) -> None:
        """Record ``stage`` as done and save."""
        self._stages.append(stage.value)
        self._save()

    def _save(self) -> None:
        """Write the state, stamped with the current UTC time, to ``_partial/state.json``."""
        state = {
            "total_images": self._total_images,
            "stages": self._stages,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        key = s3_io.partial_key(self._s3_prefix, self._source_id, _STATE_FILE)
        s3_io.write_json_s3(self._s3, self._bucket, key, state)
