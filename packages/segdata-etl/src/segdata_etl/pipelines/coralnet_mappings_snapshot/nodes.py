"""Pure node of the CoralNet mapping snapshot: the serialisation, and no read or write."""

from __future__ import annotations

import json

from segdata_etl.label_maps.coralnet_api import CoralNetLabelMappings


def snapshot_json(mappings: CoralNetLabelMappings) -> str:
    """The snapshot file text of ``mappings``: indented JSON with a trailing newline."""
    return json.dumps(mappings.to_json(), indent=2) + "\n"
