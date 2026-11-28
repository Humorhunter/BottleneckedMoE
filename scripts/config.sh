#!/usr/bin/env bash
set -euo pipefail

export SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

export CONDA_ENV="${CONDA_ENV:-swirl}"
export CONDA_SH="${CONDA_SH:-/villa/huangyt24-srt/miniconda3/etc/profile.d/conda.sh}"

export TEACHER="${TEACHER:-Qwen/Qwen3-0.6B}"
export DATASET="${DATASET:-HuggingFaceFW/fineweb-edu}"
export DATASET_NAME="${DATASET_NAME:-sample-10BT}"
export DATASET_SPLIT="${DATASET_SPLIT:-train}"
export TEXT_KEY="${TEXT_KEY:-text}"
export MAX_SAMPLES="${MAX_SAMPLES:-}"

export SEQ_LEN="${SEQ_LEN:-2048}"
export BATCH_SIZE="${BATCH_SIZE:-4}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export DTYPE="${DTYPE:-bfloat16}"
export BF16="${BF16:-1}"

export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export PREPARE_GPU="${PREPARE_GPU:-0}"
export SEED="${SEED:-42}"
export LOG_EVERY="${LOG_EVERY:-10}"

export OUTPUT_ROOT="${OUTPUT_ROOT:-${REPO_ROOT}/outputs/qwen3_06b}"
export STUDENT_DIR="${STUDENT_DIR:-${OUTPUT_ROOT}/student}"
export STAGE1_DIR="${STAGE1_DIR:-${OUTPUT_ROOT}/stage1}"
export STAGE2_DIR="${STAGE2_DIR:-${OUTPUT_ROOT}/stage2}"

export KEEP_GROUPS="${KEEP_GROUPS:-2}"
export NUM_EXPERTS="${NUM_EXPERTS:-8}"
export TOP_K="${TOP_K:-2}"
export GROUP_TARGET="${GROUP_TARGET:-block}"
export RIDGE="${RIDGE:-1e-4}"
export USE_NARROW_OPROJ="${USE_NARROW_OPROJ:-0}"
export CLOSED_LOOP="${CLOSED_LOOP:-1}"
export PREPARE_BATCHES="${PREPARE_BATCHES:-64}"
export FIT_BLOCK_BATCHES="${FIT_BLOCK_BATCHES:-16}"

export USE_MOE="${USE_MOE:-1}"
export TRAIN_ATTN="${TRAIN_ATTN:-0}"

export STAGE1_EPOCHS_PER_LAYER="${STAGE1_EPOCHS_PER_LAYER:-1}"
export STAGE1_MAX_STEPS_PER_LAYER="${STAGE1_MAX_STEPS_PER_LAYER:-}"
export STAGE1_LR="${STAGE1_LR:-1e-4}"
export STAGE1_WEIGHT_DECAY="${STAGE1_WEIGHT_DECAY:-0.0}"
export STAGE1_MAX_GRAD_NORM="${STAGE1_MAX_GRAD_NORM:-1.0}"

export STAGE2_EPOCHS="${STAGE2_EPOCHS:-1}"
export STAGE2_MAX_STEPS="${STAGE2_MAX_STEPS:-}"
export STAGE2_LR="${STAGE2_LR:-1e-4}"
export STAGE2_WEIGHT_DECAY="${STAGE2_WEIGHT_DECAY:-0.0}"
export STAGE2_MAX_GRAD_NORM="${STAGE2_MAX_GRAD_NORM:-1.0}"
export STAGE2_TEMPERATURE="${STAGE2_TEMPERATURE:-1.0}"
export STAGE2_ALPHA="${STAGE2_ALPHA:-0.5}"
export STAGE2_BETA="${STAGE2_BETA:-0.1}"
export STAGE2_HIDDEN_DECAY="${STAGE2_HIDDEN_DECAY:-1.0}"

export EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-}"

activate_env() {
    if [ -n "${CONDA_SH:-}" ] && [ -f "${CONDA_SH}" ]; then
        # shellcheck disable=SC1090
        source "${CONDA_SH}"
        conda activate "${CONDA_ENV}"
    fi
}
