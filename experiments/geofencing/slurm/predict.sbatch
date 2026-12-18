#!/bin/bash
#SBATCH --job-name=geofencing
#SBATCH --account=vision-beery
#SBATCH --qos=vision-beery-main
#SBATCH --partition=vision-beery-l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=4:00:00
#SBATCH --output=/data/vision/beery/scratch/viktordo/mermaid-segmentation/logs/slurm-%x-%j.out
#SBATCH --error=/data/vision/beery/scratch/viktordo/mermaid-segmentation/logs/slurm-%x-%j.err

# Genus predictions for geographic gating (experiments/geofencing/predict.py) of one checkpoint at 768x768 px on the
# genus-eligible CoralNet test sources (genus_ok in ELIG, from experiments/geofencing/eligibility.py): genus softmax at
# every annotated point, and base / gated all-pixel genus shares with GATE (from build_gate.py).
# Ground truth comes from configs/class_to_concepts.csv. Batch size 2: the 703-channel cd275k model runs out of GPU
# memory at 8 (768 px probability maps).
# Writes experiments/geofencing/outputs/pred_<NAME>/.
#
# Usage: sbatch [--job-name=...] experiments/geofencing/slurm/predict.sbatch CHECKPOINT NAME [CONCEPT_ID2NAME] [GATE] [ELIG] [SOURCES]
#   CONCEPT_ID2NAME defaults to concept_id2name.json next to the checkpoint.
#   GATE defaults to experiments/geofencing/outputs/gate_allow.json.
#   ELIG defaults to experiments/geofencing/outputs/eligibility_test.csv.
#   SOURCES (one quoted, space-separated argument) replaces the genus-eligible sources from ELIG.
set -euo pipefail
CKPT="${1:?usage: predict.sbatch CHECKPOINT NAME [CONCEPT_ID2NAME] [GATE] [ELIG]}"
NAME="${2:?usage: predict.sbatch CHECKPOINT NAME [CONCEPT_ID2NAME] [GATE] [ELIG]}"
CONCEPTS="${3:-$(dirname "$CKPT")/concept_id2name.json}"
GATE="${4:-experiments/geofencing/outputs/gate_allow.json}"
ELIG="${5:-experiments/geofencing/outputs/eligibility_test.csv}"
SOURCE_LIST="${6:-}"

REPO=/data/vision/beery/scratch/viktordo/mermaid-segmentation
SCRATCH=/data/vision/beery/scratch/viktordo
export HOME=$SCRATCH/home
export HF_HOME=$SCRATCH/hf-cache
export XDG_CACHE_HOME=$SCRATCH/.cache
export TMPDIR=$SCRATCH/tmp
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$HOME" "$TMPDIR" "$HF_HOME" "$REPO/logs"

cd "$REPO"
set -a; . ./.env; set +a

if [[ -n "$SOURCE_LIST" ]]; then read -r -a SOURCES <<< "$SOURCE_LIST"; else
read -r -a SOURCES <<< "$(.venv/bin/python -c "
import pandas as pd
e = pd.read_csv('$ELIG')
print(' '.join(map(str, sorted(e.source_id[e.genus_ok]))))")"
fi
OUT=experiments/geofencing/outputs/pred_${NAME}
echo "[batch] node=$(hostname) job=${SLURM_JOB_ID:-} ckpt=${CKPT} concepts=${CONCEPTS} gate=${GATE} sources=${#SOURCES[@]} out=${OUT} start=$(date +%T)"
.venv/bin/python experiments/geofencing/predict.py --split test --sources "${SOURCES[@]}" \
    --checkpoint "$CKPT" --concept-id2name "$CONCEPTS" --allow "$GATE" \
    --resolution 768 --batch-size 2 --out-dir "$OUT"
echo "[batch] done=$(date +%T)"
