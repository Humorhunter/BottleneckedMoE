#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

ARGS=(
    --student-dir "${STAGE1_DIR}"
    --teacher "${TEACHER}"
    --dataset "${DATASET}"
    --dataset-name "${DATASET_NAME}"
    --split "${DATASET_SPLIT}"
    --text-key "${TEXT_KEY}"
    --output-dir "${STAGE2_DIR}"
    --seq-len "${SEQ_LEN}"
    --batch-size "${BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --num-proc "${NUM_PROC}"
    --epochs "${STAGE2_EPOCHS}"
    --lr "${STAGE2_LR}"
    --weight-decay "${STAGE2_WEIGHT_DECAY}"
    --max-grad-norm "${STAGE2_MAX_GRAD_NORM}"
    --temperature "${STAGE2_TEMPERATURE}"
    --alpha "${STAGE2_ALPHA}"
    --beta "${STAGE2_BETA}"
    --hidden-decay "${STAGE2_HIDDEN_DECAY}"
    --dtype "${DTYPE}"
    --seed "${SEED}"
    --log-every "${LOG_EVERY}"
    --shuffle-buffer "${SHUFFLE_BUFFER}"
)

if [ -n "${MAX_SAMPLES}" ]; then
    ARGS+=(--max-samples "${MAX_SAMPLES}")
fi
if [ -n "${STAGE2_MAX_STEPS}" ]; then
    ARGS+=(--max-steps "${STAGE2_MAX_STEPS}")
fi
if [ "${STREAMING}" = "1" ]; then
    ARGS+=(--streaming)
fi
if [ "${BF16}" = "1" ]; then
    ARGS+=(--bf16)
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
    "${REPO_ROOT}/scripts/train_stage2.py" "${ARGS[@]}" "$@"
