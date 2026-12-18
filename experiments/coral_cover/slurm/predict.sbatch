#!/bin/bash
#SBATCH --job-name=coral-cover
#SBATCH --account=vision-beery
#SBATCH --qos=vision-beery-main
#SBATCH --partition=vision-beery-l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=/data/vision/beery/scratch/viktordo/mermaid-segmentation/logs/slurm-%x-%j.out
#SBATCH --error=/data/vision/beery/scratch/viktordo/mermaid-segmentation/logs/slurm-%x-%j.err

# Per-image and per-point live hard coral cover (experiments/coral_cover/predict.py) of one checkpoint at 768x768 on
# the viable CoralNet test sources: >= 100 images, >= 5% live hard coral cover and <= 5% coral labels without an order,
# read from ELIG (experiments/coral_cover/eligibility.py). Ground truth comes from configs/class_to_concepts.csv.
# Batch size 2: the 703-channel cd275k model runs out of GPU memory at 8 (768 px probability maps).
# Writes experiments/coral_cover/outputs/pred_<NAME>{,_points}.parquet.
#
# Usage: sbatch [--job-name=...] experiments/coral_cover/slurm/predict.sbatch CHECKPOINT NAME [CONCEPT_ID2NAME] [ELIG] [SOURCES]
#   CONCEPT_ID2NAME defaults to concept_id2name.json next to the checkpoint.
#   ELIG defaults to experiments/coral_cover/outputs/eligibility_test_final_resmixed.csv.
#   SOURCES (one quoted, space-separated argument) replaces the viable sources from ELIG.
set -euo pipefail
CKPT="${1:?usage: predict.sbatch CHECKPOINT NAME [CONCEPT_ID2NAME] [ELIG]}"
NAME="${2:?usage: predict.sbatch CHECKPOINT NAME [CONCEPT_ID2NAME] [ELIG]}"
CONCEPTS="${3:-$(dirname "$CKPT")/concept_id2name.json}"
ELIG="${4:-experiments/coral_cover/outputs/eligibility_test_final_resmixed.csv}"
SOURCE_LIST="${5:-}"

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
v = e[(e.images >= 100) & (e.live_cover >= 0.05) & (e.coral_no_order_frac <= 0.05)]
print(' '.join(map(str, sorted(v.source_id))))")"
fi
OUT=experiments/coral_cover/outputs/pred_${NAME}
echo "[batch] node=$(hostname) job=${SLURM_JOB_ID:-} ckpt=${CKPT} concepts=${CONCEPTS} sources=${#SOURCES[@]} out=${OUT}"
.venv/bin/python experiments/coral_cover/predict.py --split test --sources "${SOURCES[@]}" \
    --checkpoint "$CKPT" --concept-id2name "$CONCEPTS" --resolution 768 --batch-size 2 \
    --out "${OUT}.parquet" --points-out "${OUT}_points.parquet"
