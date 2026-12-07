#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

if [ ! -f "${PREPARE_DIR}/student.pt" ]; then
    echo "[stage1] ERROR: ${PREPARE_DIR}/student.pt not found; run run_prepare.sh first." >&2
    exit 1
fi

if [ "${STAGE1_AUTO_BATCH_SIZE}" = "1" ]; then
    mkdir -p "${BATCH_PROBE_DIR}"
    BATCH_JSON="${BATCH_PROBE_DIR}/stage1.json"
    PROBE_ARGS=(
        --stage stage1
        --student-dir "${PREPARE_DIR}"
        --teacher "${TEACHER}"
        --seq-len "${SEQ_LEN}"
        --device "${BATCH_PROBE_DEVICE}"
        --dtype "${DTYPE}"
        --max-batch "${BATCH_PROBE_MAX}"
        --min-batch "${BATCH_PROBE_MIN}"
        --min-delta "${BATCH_PROBE_MIN_DELTA}"
        --safety "${BATCH_PROBE_SAFETY}"
        --output "${BATCH_JSON}"
    )
    if [ "${BF16}" = "1" ]; then
        PROBE_ARGS+=(--bf16)
    fi
    if [ "${USE_MOE}" != "1" ]; then
        PROBE_ARGS+=(--no-moe)
    fi
    if [ "${TRAIN_ATTN}" = "1" ]; then
        PROBE_ARGS+=(--train-attn)
    fi
    if [ "${TRUST_REMOTE_CODE}" = "1" ]; then
        PROBE_ARGS+=(--trust-remote-code)
    fi
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/probe_batch_size.py" "${PROBE_ARGS[@]}"
    STAGE1_BATCH_SIZE="$("${PYTHON_BIN}" -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["recommended_batch_size"]))' "${BATCH_JSON}")"
    export STAGE1_BATCH_SIZE
    echo "[stage1] auto batch size=${STAGE1_BATCH_SIZE} (${BATCH_JSON})"
fi

echo "[stage1] STAGE1_BATCH_SIZE=${STAGE1_BATCH_SIZE} STAGE1_GRAD_ACCUM=${STAGE1_GRAD_ACCUM} NUM_WORKERS=${NUM_WORKERS} NPROC_PER_NODE=${NPROC_PER_NODE} SEQ_LEN=${SEQ_LEN}"
echo "[stage1] effective sequences/step=$((STAGE1_BATCH_SIZE * NPROC_PER_NODE * STAGE1_GRAD_ACCUM)), tokens/step=$((STAGE1_BATCH_SIZE * SEQ_LEN * NPROC_PER_NODE * STAGE1_GRAD_ACCUM))"
echo "[stage1] carry mode: 1 teacher + 1 student layer per step, all layers updated each pass"
echo "[stage1] passes=${STAGE1_EPOCHS_PER_LAYER} max_steps/pass=${STAGE1_MAX_STEPS_PER_LAYER:-none} fit_block=${STAGE1_FIT_BLOCK}"

ARGS=(
    --student-dir "${PREPARE_DIR}"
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
    --warmup-steps "${STAGE1_WARMUP_STEPS}"
    --weight-decay "${STAGE1_WEIGHT_DECAY}"
    --max-grad-norm "${STAGE1_MAX_GRAD_NORM}"
    --ridge "${RIDGE}"
    --fit-block-batches "${FIT_BLOCK_BATCHES}"
    --save-every "${STAGE1_SAVE_EVERY}"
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
if [ "${STAGE1_FIT_BLOCK}" != "1" ]; then
    ARGS+=(--skip-fit-block)
fi
LR_JSON="${STAGE1_LR_JSON}"
if [ -z "${LR_JSON}" ] && [ "${STAGE1_USE_LR_JSON}" = "1" ] && [ -f "${LR_TEST_OUTPUT}" ]; then
    LR_JSON="${LR_TEST_OUTPUT}"
fi
if [ -n "${LR_JSON}" ]; then
    if [ -f "${LR_JSON}" ]; then
        echo "[stage1] per-layer lr from ${LR_JSON} (scale=${STAGE1_LR_SCALE})"
        ARGS+=(--lr-json "${LR_JSON}" --lr-scale "${STAGE1_LR_SCALE}")
    else
        echo "[stage1] WARNING: STAGE1_LR_JSON=${LR_JSON} not found, falling back to --lr ${STAGE1_LR}"
    fi
fi

torchrun \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${REPO_ROOT}/scripts/train_stage1.py" "${ARGS[@]}" "$@"
