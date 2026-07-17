#!/usr/bin/env bash
# Start training from config (smoke or full)
# Usage:
#   bash scripts/by2593_u1_train.sh configs/by2593_t2i_smoke.yaml
#   bash scripts/by2593_u1_train.sh configs/by2593_t2i_full.yaml
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CFG="${1:-configs/by2593_t2i_smoke.yaml}"

source /scratch/by2593/miniconda3/etc/profile.d/conda.sh
conda activate bagel

export HF_HOME="${HF_HOME:-/scratch/by2593/hf_cache}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

./train.sh "$CFG"
