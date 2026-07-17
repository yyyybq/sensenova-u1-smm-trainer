#!/usr/bin/env bash
# One-time setup for SenseNova-U1 LoRA trainer on /scratch/by2593
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

source /scratch/by2593/miniconda3/etc/profile.d/conda.sh
conda activate bagel

export HF_HOME="${HF_HOME:-/scratch/by2593/hf_cache}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
MODEL_SHA="749fb605230f216d7a7cc0202bfb28369805466b"

# 1) Ensure model snapshot exists
python -m train_u1.scripts.download_model

# 2) Install pinned upstream modeling files into the actual snapshot path
SNAPSHOT_PATH=""
for base in "$HF_HOME" "/scratch/by2593/.huggingface" "/scratch/by2593/hf_cache"; do
  cand="$base/models--sensenova--SenseNova-U1-8B-MoT/snapshots/$MODEL_SHA"
  if [[ -d "$cand" ]]; then
    SNAPSHOT_PATH="$cand"
    break
  fi
done

if [[ -z "$SNAPSHOT_PATH" ]]; then
  echo "[ERR] Cannot find model snapshot for sha $MODEL_SHA" >&2
  echo "Searched under: $HF_HOME, /scratch/by2593/.huggingface, /scratch/by2593/hf_cache" >&2
  exit 2
fi

python -m train_u1.scripts.install_modeling_into_snapshot \
  --src /scratch/by2593/SenseNova-U1/src/sensenova_u1/models/neo_unify \
  --snapshot "$SNAPSHOT_PATH"

echo "[OK] setup done"
