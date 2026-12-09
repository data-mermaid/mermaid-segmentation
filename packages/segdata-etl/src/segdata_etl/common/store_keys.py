"""The keys new bytes are stored under in the image store, so a published object is never replaced.

An image or mask whose unsuffixed key the image store already holds with other bytes gets a key
suffixed with the first hex digits of its CRC64NVME.
"""

from __future__ import annotations

import base64
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from segdata_etl.common.release import list_keys
from segdata_etl.common.s3_objects import head_with_checksum
from segdata_spec import DATASET_BUCKET

# Hex digits of the CRC64NVME that suffix the key of an image whose bytes changed.
_CRC_SUFFIX_LENGTH = 8
# A CRC suffix of a stored key, before an optional mask tail and the extension.
_CRC_SUFFIX = re.compile(rf"~[0-9a-f]{{{_CRC_SUFFIX_LENGTH}}}(?=(?:_mask|_label)?\.[^./]+$)")
_EXTENSION = re.compile(r"\.[^./]+$")
# The key, size and CRC64NVME columns of an images row's image.
IMAGE_COLUMNS = ("key", "size", "crc64nvme")
# The key, size and CRC64NVME columns of an images row's mask.
MASK_COLUMNS = ("mask_key", "mask_size", "mask_crc64nvme")


def stored_ids(client: Any, image_prefix: str) -> frozenset[str]:
    """Return the stored keys under ``image_prefix``, each less its extension and CRC suffix.

    A key directly under the prefix gives its image id; a mask key keeps its ``_mask`` or
    ``_label`` tail, so ``g/a~0a1b2c3d_mask.png`` gives ``g/a_mask``.
    """
    return frozenset(
        _EXTENSION.sub("", _CRC_SUFFIX.sub("", key[len(image_prefix) :]))
        for key in list_keys(client, DATASET_BUCKET, image_prefix)
    )


def stored_matches(
    client: Any,
    rows: Sequence[Mapping[str, Any]],
    stored: frozenset[str],
    image_prefix: str,
    *,
    columns: tuple[str, str, str] = IMAGE_COLUMNS,
) -> frozenset[str]:
    """Return the ids whose unsuffixed key in the image store holds the probed bytes.

    ``columns`` name the key, size and CRC64NVME of the object compared, the image by default.
    Only an id ``stored`` holds is checked, by a HEAD of ``image_prefix`` plus its unsuffixed key;
    equal bytes are an equal size and CRC64NVME.
    """
    key_column, size_column, crc_column = columns
    matches = set()
    for row in rows:
        image_id = str(row["image_id"])
        if image_id not in stored:
            continue
        head = head_with_checksum(client, DATASET_BUCKET, image_prefix + row[key_column])
        if head is not None and (head["ContentLength"], head["ChecksumCRC64NVME"]) == (
            row[size_column],
            row[crc_column],
        ):
            matches.add(image_id)
    return frozenset(matches)


def assign_pool_keys(
    rows: Sequence[Mapping[str, Any]],
    stored: frozenset[str],
    matches: frozenset[str],
    make_key: Callable[[Mapping[str, Any], str], str],
    *,
    columns: tuple[str, str, str] = IMAGE_COLUMNS,
) -> list[str]:
    """Return one key per probed row, such that a published object is never replaced.

    ``columns`` name the row's key, size and CRC64NVME of the object keyed, the image by default.
    An object keeps its unsuffixed key when ``stored``, the ids the image store holds it for,
    lacks the id or ``matches`` holds it. Any other object gets ``make_key(row, suffix)``, the
    suffix being the first hex digits of its CRC64NVME.
    """
    key_column, _, crc_column = columns
    keys = []
    for row in rows:
        image_id = str(row["image_id"])
        if image_id not in stored or image_id in matches:
            keys.append(row[key_column])
        else:
            keys.append(make_key(row, base64.b64decode(row[crc_column]).hex()[:_CRC_SUFFIX_LENGTH]))
    return keys
