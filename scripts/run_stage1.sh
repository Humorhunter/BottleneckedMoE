#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

ARGS=(
    --student-dir "${STUDENT_DIR}"
    --teacher "${TEACHER}"
    --dataset "${DATASET}"
    --split "${DATASET_SPLIT}"
    --text-key "${TEXT_KEY}"
    --output-dir "${STAGE1_DIR}"
    --seq-len "${SEQ_LEN}"
    --batch-size "${STAGE1_BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --num-proc "${NUM_PROC}"
    --epochs-per-layer "${STAGE1_EPOCHS_PER_LAYER}"
    --grad-accum-steps "${STAGE1_GRAD_ACCUM}"
    --lr "${STAGE1_LR}"
    --weight-decay "${STAGE1_WEIGHT_DECAY}"
    --max-grad-norm "${STAGE1_MAX_GRAD_NORM}"
    --ridge "${RIDGE}"
    --fit-block-batches "${FIT_BLOCK_BATCHES}"
    --dtype "${DTYPE}"
    --seed "${SEED}"
    --log-every "${LOG_EVERY}"
    --shuffle-buffer "${SHUFFLE_BUFFER}"
)

if [ -n "${MAX_SAMPLES}" ]; then
    ARGS+=(--max-samples "${MAX_SAMPLES}")
fi
if [ -n "${STAGE1_MAX_STEPS_PER_LAYER}" ]; then
    ARGS+=(--max-steps-per-layer "${STAGE1_MAX_STEPS_PER_LAYER}")
fi
if [ "${DATA_MODE}" = "streaming" ]; then
    ARGS+=(--streaming)
fi
if [ "${BF16}" = "1" ]; then
    ARGS+=(--bf16)
fi
if [ "${USE_MOE}" != "1" ]; then
    ARGS+=(--no-moe)
fi
if [ "${TRAIN_ATTN}" = "1" ]; then
    ARGS+=(--train-attn)
fi

torchrun \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${REPO_ROOT}/scripts/train_stage1.py" "${ARGS[@]}" "$@"
