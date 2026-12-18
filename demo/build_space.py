"""Assemble the concept explorer's Hugging Face Space, laid out like ``datamermaid/mermaid-segmentation``.

    .venv/bin/python demo/build_space.py --out /path/to/out \\
        --checkpoint /path/to/cbm_final_resmixed/model_step50000 \\
        --model-config experiments/model_comparison/configs/model_config_cbm_dpt_lora_vitl_768.yaml

* ``<out>/space``: the Space repo. Demo code, sample images, the header logo, and the metadata that must match the
  checkpoint (``id2label.json``, ``concept_id2name.json``, ``model_config.yaml``, ``class_to_concepts.csv``).
  ``mermaidseg`` is installed from the git commit pinned in ``requirements.txt`` (``--mermaidseg-ref``, default:
  this checkout's ``HEAD``, which must be pushed).
* ``<out>/weights``: the private model repo the Space downloads at startup. ``model.safetensors`` holds the model
  weights only (no optimizer state). The DINOv3 backbone config is not bundled: like the old Space, the app needs an
  ``HF_TOKEN`` that has accepted the DINOv3 license.

Nothing is uploaded.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

from inference import _load_state_dict
from safetensors.torch import save_file

DEMO_DIR = Path(__file__).resolve().parent
REPO_DIR = DEMO_DIR.parent
DEMO_FILES = ("concept_explorer.py", "explorer_core.py", "inference.py", "sam_editor.py")
METADATA_FILES = ("id2label.json", "concept_id2name.json")
GITHUB_REPO = "https://github.com/data-mermaid/mermaid-segmentation.git"


def head_commit() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True).strip()


def build_space(out: Path, checkpoint: Path, model_config: Path, mermaidseg_ref: str) -> None:
    shutil.copytree(DEMO_DIR / "space", out, ignore=shutil.ignore_patterns("__pycache__"))
    for name in DEMO_FILES:
        shutil.copy(DEMO_DIR / name, out / name)
    shutil.copytree(DEMO_DIR / "static", out / "static")
    shutil.copytree(DEMO_DIR / "logos", out / "logos")
    shutil.copy(REPO_DIR / "configs" / "class_to_concepts.csv", out / "class_to_concepts.csv")
    for name in METADATA_FILES:
        shutil.copy(checkpoint.parent / name, out / name)
    shutil.copy(model_config, out / "model_config.yaml")
    req = out / "requirements.txt"
    req.write_text(
        req.read_text()
        .replace("@MERMAIDSEG_REF", f"@{mermaidseg_ref}")
        .replace("GITHUB_REPO", GITHUB_REPO)
    )


def build_weights(out: Path, checkpoint: Path) -> None:
    out.mkdir(parents=True)
    state_dict = _load_state_dict(str(checkpoint), "cpu")
    save_file({k: v.clone().contiguous() for k, v in state_dict.items()}, out / "model.safetensors")
    (out / "README.md").write_text(
        "---\nlicense: other\n---\n\n# ReefFormer demo weights\n\nModel weights (no optimizer state) of the concept "
        f"bottleneck model used by the `wcs-mermaid/reefformer-demo` Space, exported from `{checkpoint.parent.name}/"
        f"{checkpoint.name}`. The DINOv3 backbone weights inside are under Meta's DINOv3 license.\n"
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", type=Path, required=True, help="output folder (must not exist)")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--model-config", type=Path, required=True)
    p.add_argument(
        "--mermaidseg-ref", default=None, help="git commit of mermaidseg (default: HEAD)"
    )
    args = p.parse_args()
    args.out.mkdir(parents=True)
    ref = args.mermaidseg_ref or head_commit()
    build_space(args.out / "space", args.checkpoint, args.model_config, ref)
    build_weights(args.out / "weights", args.checkpoint)
    print(
        f"Space files: {args.out / 'space'} (mermaidseg @ {ref})\nWeights: {args.out / 'weights'}"
    )


if __name__ == "__main__":
    main()
