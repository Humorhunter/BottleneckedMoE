#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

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
    --num-proc "${NUM_PROC}"
    --dtype "${DTYPE}"
    --shuffle-buffer "${SHUFFLE_BUFFER}"
)

if [ -n "${MAX_SAMPLES}" ]; then
    ARGS+=(--max-samples "${MAX_SAMPLES}")
fi
if [ -n "${EVAL_MAX_BATCHES}" ]; then
    ARGS+=(--max-batches "${EVAL_MAX_BATCHES}")
fi
if [ "${STREAMING}" = "1" ]; then
    ARGS+=(--streaming)
fi
if [ "${USE_MOE}" != "1" ]; then
    ARGS+=(--no-moe)
fi

torchrun \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${REPO_ROOT}/scripts/evaluate.py" "${ARGS[@]}" "$@"
