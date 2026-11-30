#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

export CUDA_VISIBLE_DEVICES="${LR_TEST_GPU:-0}"

echo "[lr-test] min=${LR_TEST_MIN_LR} max=${LR_TEST_MAX_LR} steps=${LR_TEST_STEPS} batch=${LR_TEST_BATCH_SIZE} layers='${LR_TEST_LAYERS:-all}' gpu=${CUDA_VISIBLE_DEVICES}"

ARGS=(
    --student-dir "${STUDENT_DIR}"
    --teacher "${TEACHER}"
    --dataset "${DATASET}"
    --split "${DATASET_SPLIT}"
    --text-key "${TEXT_KEY}"
    --seq-len "${SEQ_LEN}"
    --batch-size "${LR_TEST_BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --num-proc "${NUM_PROC}"
    --min-lr "${LR_TEST_MIN_LR}"
    --max-lr "${LR_TEST_MAX_LR}"
    --num-steps "${LR_TEST_STEPS}"
    --loss-tolerance "${LR_TEST_LOSS_TOLERANCE}"
    --update-ratio-limit "${LR_TEST_UPDATE_RATIO_LIMIT}"
    --dtype "${DTYPE}"
    --seed "${SEED}"
    --shuffle-buffer "${SHUFFLE_BUFFER}"
    --output-json "${LR_TEST_OUTPUT}"
)

if [ -n "${MAX_SAMPLES}" ]; then
    ARGS+=(--max-samples "${MAX_SAMPLES}")
fi
if [ -n "${LR_TEST_LAYERS}" ]; then
    ARGS+=(--layers "${LR_TEST_LAYERS}")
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

python "${REPO_ROOT}/scripts/lr_range_test.py" "${ARGS[@]}" "$@"
