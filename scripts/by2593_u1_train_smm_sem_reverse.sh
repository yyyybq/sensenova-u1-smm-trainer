#!/usr/bin/env bash
# scripts/by2593_u1_train_smm_sem_reverse.sh
#
# 7-GPU DDP LoRA training of SenseNova-U1-8B-MoT on the SMM semantic-reverse
# multi-view dataset (semantic_training_all_views_reverse.jsonl).
#
# The ThinkTrace JSONL is expanded into individual T2I pairs: for each
# reasoning_image_N in a sample, the prompt = cleaned question + reasoning
# context up to that step, and the target = reasoning_image_N.
#
# Usage:
#   bash scripts/by2593_u1_train_smm_sem_reverse.sh
#
# Run in background (nohup, survives SSH disconnect):
#   cd /scratch/by2593/sensenova-u1-lora-trainer
#   nohup bash scripts/by2593_u1_train_smm_sem_reverse.sh \
#     </dev/null >logs/smm_sem_reverse_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#   echo "PID=$!"
#
# Resume from checkpoint:
#   cd /scratch/by2593/sensenova-u1-lora-trainer
#   RESUME_FROM=artifacts/by2593_smm_sem_reverse_h200x7/checkpoints/step_002500.safetensors \
#   nohup bash scripts/by2593_u1_train_smm_sem_reverse.sh \
#     </dev/null >logs/smm_sem_reverse_resume_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#   echo "PID=$!"
#
# Tail the latest log:
#   tail -f logs/smm_sem_reverse_*.log | head -200

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

CFG="${CFG:-configs/by2593_smm_sem_reverse.yaml}"

source /scratch/by2593/miniconda3/etc/profile.d/conda.sh
conda activate bagel

export HF_HOME="${HF_HOME:-/scratch/by2593/hf_cache}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

NPROC="${NPROC:-7}"
MASTER_PORT="${MASTER_PORT:-29501}"
RESUME_FROM="${RESUME_FROM:-}"

mkdir -p logs artifacts

RESUME_ARGS=()
if [ -n "${RESUME_FROM}" ]; then
    RESUME_ARGS+=(--resume-from "${RESUME_FROM}")
fi

echo "===== SenseNova-U1 SMM sem-reverse training ====="
echo "  config:      ${CFG}"
echo "  nproc:       ${NPROC}"
echo "  master_port: ${MASTER_PORT}"
echo "  HF_HOME:     ${HF_HOME}"
echo "  resume:      ${RESUME_FROM:-none}"
echo "================================================="

exec torchrun \
    --nproc_per_node="${NPROC}" \
    --nnodes=1 \
    --master_port="${MASTER_PORT}" \
    -m train_u1.scripts.train_ddp \
    --config "${CFG}" \
    --cache-dir "${HF_HOME}" \
    "${RESUME_ARGS[@]}"
