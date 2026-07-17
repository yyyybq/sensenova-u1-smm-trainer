#!/usr/bin/env bash
# Convert Bagel replay parquet shards into train_u1-compatible parquet shards.
# Usage:
#   bash scripts/by2593_u1_prepare_data.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

source /scratch/by2593/miniconda3/etc/profile.d/conda.sh
conda activate bagel

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

IN_DIR="/scratch/by2593/Bagel-Zebra-CoT-SpaConp/datasets/replay_processed/text_to_image_2m"
OUT_DIR="artifacts/u1_data/by2593_t2i_full"

python -m train_u1.scripts.convert_bagel_parquet_to_u1 \
  --input "$IN_DIR" \
  --output "$OUT_DIR" \
  --glob "*.parquet"

echo "[OK] converted data to $OUT_DIR"
