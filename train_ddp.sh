#!/usr/bin/env bash
# train_ddp.sh — launch 7-GPU DDP training on H200s.
#
# Usage:
#   bash train_ddp.sh                                  # default config
#   bash train_ddp.sh configs/by2593_spatial_t2i.yaml  # explicit config
#   bash train_ddp.sh configs/by2593_spatial_t2i.yaml --steps 3000  # extra overrides
#
# Resume from checkpoint (set env vars before running):
#   RESUME_FROM=artifacts/by2593_spatial_t2i_h200x7/checkpoints/step_004800.safetensors \
#   RESUME_STEP=4800 \
#   bash train_ddp.sh
#
# Background with logging:
#   setsid nohup bash train_ddp.sh </dev/null >logs/ddp_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#   disown

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"

CONFIG="${1:-configs/by2593_spatial_t2i.yaml}"
shift || true

if [ ! -f "${CONFIG}" ]; then
    echo "config not found: ${CONFIG}" >&2
    ls -1 configs/*.yaml 2>/dev/null >&2 || true
    exit 2
fi

# ---------- environment ----------
export HF_HOME="${HF_HOME:-${HERE}/hf_cache}"
export PYTHONPATH="${HERE}:${PYTHONPATH:-}"

# Allow PyTorch to dynamically expand CUDA memory segments (reduces fragmentation OOM)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Silence tokenizer parallelism warning (subprocess workers)
export TOKENIZERS_PARALLELISM=false

PY="${PY:-/scratch/by2593/miniconda3/envs/bagel/bin/python}"
TORCHRUN="${TORCHRUN:-/scratch/by2593/miniconda3/envs/bagel/bin/torchrun}"
NPROC="${NPROC:-7}"
MASTER_PORT="${MASTER_PORT:-29500}"
RESUME_FROM="${RESUME_FROM:-}"
RESUME_STEP="${RESUME_STEP:-}"

# ---------- print summary ----------
echo "===== train_u1 DDP ====="
echo "  config:      ${CONFIG}"
echo "  python:      $(${PY} --version 2>&1)"
echo "  torchrun:    ${TORCHRUN}"
echo "  nproc:       ${NPROC}"
echo "  master_port: ${MASTER_PORT}"
echo "  HF_HOME:     ${HF_HOME}"
echo "  resume_from: ${RESUME_FROM:-none}"
echo "  resume_step: ${RESUME_STEP:-auto}"
echo "  extra args:  $*"
echo "========================"

mkdir -p logs

# Build optional resume flags
RESUME_ARGS=()
if [ -n "${RESUME_FROM}" ]; then
    RESUME_ARGS+=(--resume-from "${RESUME_FROM}")
fi
if [ -n "${RESUME_STEP}" ]; then
    RESUME_ARGS+=(--resume-step "${RESUME_STEP}")
fi

exec "${TORCHRUN}" \
    --nproc_per_node="${NPROC}" \
    --nnodes=1 \
    --master_port="${MASTER_PORT}" \
    -m train_u1.scripts.train_ddp \
    --config "${CONFIG}" \
    --cache-dir "${HF_HOME}" \
    "${RESUME_ARGS[@]}" \
    "$@"
