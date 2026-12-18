#!/bin/bash
#SBATCH --job-name=genus-diversity
#SBATCH --account=vision-beery
#SBATCH --qos=vision-beery-main
#SBATCH --partition=vision-beery-l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --output=/data/vision/beery/scratch/viktordo/mermaid-segmentation/logs/slurm-%x-%j.out
#SBATCH --error=/data/vision/beery/scratch/viktordo/mermaid-segmentation/logs/slurm-%x-%j.err

# Per-point and per-image live hard coral genera / families (experiments/genus_diversity/predict.py) of one checkpoint
# at 768x768 on the viable CoralNet test sources for coral cover: >= 100 images, >= 5% live hard coral cover and
# <= 5% coral labels without an order, read from ELIG (experiments/coral_cover/eligibility.py). Which of them are
# reliably labelled to genus / family is decided in the notebook from the points. Ground truth comes from
# configs/class_to_concepts.csv. The 'genus_shared' level restricts the genus head to the genus channels of RESTRICT
# (default: the final model's concept_id2name.json).
# Batch size 2: the 703-channel cd275k model runs out of GPU memory at 8 (768 px probability maps).
# Writes experiments/genus_diversity/outputs/pred_<NAME>{,_dense,_hist,_images}.parquet.
#
# Usage: sbatch [--job-name=...] experiments/genus_diversity/slurm/predict.sbatch CHECKPOINT NAME [CONCEPT_ID2NAME] [ELIG] [SOURCES]
#   CONCEPT_ID2NAME defaults to concept_id2name.json next to the checkpoint.
#   ELIG defaults to experiments/coral_cover/outputs/eligibility_test_final_resmixed.csv.
#   SOURCES (one quoted, space-separated argument) replaces the viable sources from ELIG.
set -euo pipefail
CKPT="${1:?usage: predict.sbatch CHECKPOINT NAME [CONCEPT_ID2NAME] [ELIG]}"
NAME="${2:?usage: predict.sbatch CHECKPOINT NAME [CONCEPT_ID2NAME] [ELIG]}"
CONCEPTS="${3:-$(dirname "$CKPT")/concept_id2name.json}"
ELIG="${4:-experiments/coral_cover/outputs/eligibility_test_final_resmixed.csv}"
SOURCE_LIST="${5:-}"
RESTRICT="${RESTRICT:-/data/vision/beery/scratch/sauder/mermaid-segmentation/nbs/model_checkpoints/cbm_final_resmixed/concept_id2name.json}"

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
OUT=experiments/genus_diversity/outputs/pred_${NAME}
echo "[batch] node=$(hostname) job=${SLURM_JOB_ID:-} ckpt=${CKPT} concepts=${CONCEPTS} sources=${#SOURCES[@]} out=${OUT}"
.venv/bin/python experiments/genus_diversity/predict.py --split test --sources "${SOURCES[@]}" \
    --checkpoint "$CKPT" --concept-id2name "$CONCEPTS" --restrict-genus-to "$RESTRICT" \
    --resolution 768 --batch-size 2 --out "${OUT}.parquet"
