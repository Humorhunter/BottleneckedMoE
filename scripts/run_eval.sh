#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"
activate_env

ARGS=(
    --teacher "${TEACHER}"
    --student-dir "${STAGE2_DIR}"
    --dataset "${DATASET}"
    --dataset-name "${DATASET_NAME}"
    --split "${DATASET_SPLIT}"
    --text-key "${TEXT_KEY}"
    --seq-len "${SEQ_LEN}"
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --dtype "${DTYPE}"
)

if [ -n "${MAX_SAMPLES}" ]; then
    ARGS+=(--max-samples "${MAX_SAMPLES}")
fi
if [ -n "${EVAL_MAX_BATCHES}" ]; then
    ARGS+=(--max-batches "${EVAL_MAX_BATCHES}")
fi
if [ "${USE_MOE}" != "1" ]; then
    ARGS+=(--no-moe)
fi

CUDA_VISIBLE_DEVICES="${PREPARE_GPU}" python "${REPO_ROOT}/scripts/evaluate.py" "${ARGS[@]}" "$@"
