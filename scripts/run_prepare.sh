#!/usr/bin/env bash
set -euo pipefail

export NEW_RUN="${NEW_RUN:-1}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

ARGS=(
    --teacher "${TEACHER}"
    --dataset "${DATASET}"
    --split "${DATASET_SPLIT}"
    --text-key "${TEXT_KEY}"
    --output-dir "${PREPARE_DIR}"
    --seq-len "${SEQ_LEN}"
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --num-proc "${NUM_PROC}"
    --num-batches "${PREPARE_BATCHES}"
    --keep-groups "${KEEP_GROUPS}"
    --num-experts "${NUM_EXPERTS}"
    --top-k "${TOP_K}"
    --group-target "${GROUP_TARGET}"
    --ridge "${RIDGE}"
    --fit-block-batches "${FIT_BLOCK_BATCHES}"
    --dtype "${DTYPE}"
    --shuffle-buffer "${SHUFFLE_BUFFER}"
)

if [ -n "${MAX_SAMPLES}" ]; then
    ARGS+=(--max-samples "${MAX_SAMPLES}")
fi
if [ "${DATA_MODE}" = "streaming" ]; then
    ARGS+=(--streaming)
fi
if [ "${CLOSED_LOOP}" = "1" ]; then
    ARGS+=(--closed-loop)
fi
if [ "${USE_NARROW_OPROJ}" = "1" ]; then
    ARGS+=(--use-narrow-oproj)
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
    "${REPO_ROOT}/scripts/prepare_student.py" "${ARGS[@]}" "$@"
