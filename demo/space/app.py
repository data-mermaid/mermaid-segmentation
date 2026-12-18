"""Hugging Face Space entry point: fetch the weights from the private model repo, then start the concept explorer.

Artifacts resolve as in ``datamermaid/mermaid-segmentation``: ``DEMO_CHECKPOINT`` (a local file, for testing) or
``DEMO_CHECKPOINT_REPO`` / ``DEMO_CHECKPOINT_FILE`` on the Hub. The metadata files are bundled next to this file.
The ``HF_TOKEN`` secret must read the weights repo and have accepted the DINOv3 license.
"""

import os
from pathlib import Path

os.environ.setdefault("GRADIO_SSR_MODE", "false")

from concept_explorer import main
from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_REPO = "wcs-mermaid/reefformer-demo-weights"
DEFAULT_CHECKPOINT_FILE = "model.safetensors"


def resolve_checkpoint() -> str:
    local = os.environ.get("DEMO_CHECKPOINT")
    if local and Path(local).is_file():
        return local
    return hf_hub_download(
        repo_id=os.environ.get("DEMO_CHECKPOINT_REPO", DEFAULT_CHECKPOINT_REPO),
        filename=os.environ.get("DEMO_CHECKPOINT_FILE", DEFAULT_CHECKPOINT_FILE),
        token=os.environ.get("HF_TOKEN"),
    )


main(
    [
        "--checkpoint",
        resolve_checkpoint(),
        "--model-config",
        str(HERE / "model_config.yaml"),
        "--id2label",
        str(HERE / "id2label.json"),
        "--concept-id2name",
        str(HERE / "concept_id2name.json"),
        "--taxonomy-csv",
        str(HERE / "class_to_concepts.csv"),
        "--sam-model",
        os.environ.get("DEMO_SAM_MODEL", "facebook/sam2.1-hiera-large"),
        "--host",
        "0.0.0.0",
        "--port",
        os.environ.get("PORT", "7860"),
    ]
)
