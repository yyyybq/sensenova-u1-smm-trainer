#!/usr/bin/env bash
# Resume/continue training from an existing LoRA checkpoint by baking it in.
# Usage:
#   bash scripts/by2593_u1_resume.sh artifacts/by2593_t2i_full/checkpoints/step_000600.safetensors configs/by2593_t2i_full.yaml 1200
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <resume_lora.safetensors> [config.yaml] [extra_steps]" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

RESUME_LORA="$1"
CFG="${2:-configs/by2593_t2i_full.yaml}"
EXTRA_STEPS="${3:-1200}"

source /scratch/by2593/miniconda3/etc/profile.d/conda.sh
conda activate bagel

export HF_HOME="${HF_HOME:-/scratch/by2593/hf_cache}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"

python -u -m train_u1.scripts.train_bf16_offload \
  --config "$CFG" \
  --upstream-lora-path "$RESUME_LORA" \
  --steps "$EXTRA_STEPS"
