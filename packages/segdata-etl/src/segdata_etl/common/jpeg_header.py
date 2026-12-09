"""Find the dimensions of a JPEG in the bytes of its header.

A baseline JPEG carries width/height inside a Start Of Frame (SOFn) marker near the start of the
file, so a header read is enough to learn ``(width, height)``.
"""

from __future__ import annotations

import struct
from typing import Final

# SOF markers that carry width/height: SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15.
# SOF4 (0xC4) is DHT, SOF8 (0xC8) is JPG, SOF12 (0xCC) is DAC — none carry dimensions.
_SOF_BYTES: Final[frozenset[int]] = frozenset(
    {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}
)


def _find_sof_dimensions(buf: bytes) -> tuple[int, int] | None:
    """Scan a JPEG byte buffer for an SOF marker; return ``(height, width)`` if found.

    Returns None if no SOF marker is present within ``buf``.
    """
    n = len(buf)
    if n < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return None
    i = 2
    while i < n - 1:
        if buf[i] != 0xFF:
            i += 1
            continue
        # Walk past padding fill bytes (0xFF 0xFF ...).
        while i < n - 1 and buf[i + 1] == 0xFF:
            i += 1
        marker = buf[i + 1]
        i += 2
        if marker == 0xD8 or marker == 0xD9:
            # SOI / EOI have no payload.
            continue
        if marker == 0xDA:
            # Start of Scan — past header data; SOF (if any) would have appeared by now.
            return None
        if i + 2 > n:
            return None
        seg_len = struct.unpack(">H", buf[i : i + 2])[0]
        if marker in _SOF_BYTES:
            # Segment: length(2) precision(1) height(2) width(2) ...
            if i + 7 > n:
                return None
            height = struct.unpack(">H", buf[i + 3 : i + 5])[0]
            width = struct.unpack(">H", buf[i + 5 : i + 7])[0]
            return height, width
        i += seg_len
    return None
