#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

if [ ! -f "${STAGE1_DIR}/student.pt" ]; then
    echo "[stage2] ERROR: ${STAGE1_DIR}/student.pt not found; stage1 did not finish. Run run_stage1.sh first." >&2
    exit 1
fi

if [ "${STAGE2_AUTO_BATCH_SIZE}" = "1" ]; then
    mkdir -p "${BATCH_PROBE_DIR}"
    BATCH_JSON="${BATCH_PROBE_DIR}/stage2.json"
    PROBE_ARGS=(
        --stage stage2
        --student-dir "${STAGE1_DIR}"
        --teacher "${TEACHER}"
        --seq-len "${SEQ_LEN}"
        --device "${BATCH_PROBE_DEVICE}"
        --dtype "${DTYPE}"
        --max-batch "${BATCH_PROBE_MAX}"
        --min-batch "${BATCH_PROBE_MIN}"
        --min-delta "${BATCH_PROBE_MIN_DELTA}"
        --safety "${BATCH_PROBE_SAFETY}"
        --kl-chunk-tokens "${STAGE2_KL_CHUNK_TOKENS}"
        --output "${BATCH_JSON}"
    )
    if [ "${BF16}" = "1" ]; then
        PROBE_ARGS+=(--bf16)
    fi
    if [ "${USE_MOE}" != "1" ]; then
        PROBE_ARGS+=(--no-moe)
    fi
    if [ "${TRUST_REMOTE_CODE}" = "1" ]; then
        PROBE_ARGS+=(--trust-remote-code)
    fi
    "${PYTHON_BIN}" "${REPO_ROOT}/scripts/probe_batch_size.py" "${PROBE_ARGS[@]}"
    STAGE2_BATCH_SIZE="$("${PYTHON_BIN}" -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["recommended_batch_size"]))' "${BATCH_JSON}")"
    export STAGE2_BATCH_SIZE
    echo "[stage2] auto batch size=${STAGE2_BATCH_SIZE} (${BATCH_JSON})"
fi

ARGS=(
    --student-dir "${STAGE1_DIR}"
    --teacher "${TEACHER}"
    --dataset "${DATASET}"
    --split "${DATASET_SPLIT}"
    --text-key "${TEXT_KEY}"
    --output-dir "${STAGE2_DIR}"
    --seq-len "${SEQ_LEN}"
    --batch-size "${STAGE2_BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --num-proc "${NUM_PROC}"
    --epochs "${STAGE2_EPOCHS}"
    --lr "${STAGE2_LR}"
    --warmup-steps "${STAGE2_WARMUP_STEPS}"
    --weight-decay "${STAGE2_WEIGHT_DECAY}"
    --max-grad-norm "${STAGE2_MAX_GRAD_NORM}"
    --temperature "${STAGE2_TEMPERATURE}"
    --kl-chunk-tokens "${STAGE2_KL_CHUNK_TOKENS}"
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
if [ "${DATA_MODE}" = "streaming" ]; then
    ARGS+=(--streaming)
fi
if [ "${BF16}" = "1" ]; then
    ARGS+=(--bf16)
fi
if [ "${USE_MOE}" != "1" ]; then
    ARGS+=(--no-moe)
fi
if [ "${STAGE2_USE_DEEPSPEED}" = "1" ]; then
    if [ ! -f "${STAGE2_DEEPSPEED_CONFIG}" ]; then
        echo "[stage2] ERROR: DeepSpeed config not found: ${STAGE2_DEEPSPEED_CONFIG}" >&2
        exit 1
    fi
    ARGS+=(--deepspeed-config "${STAGE2_DEEPSPEED_CONFIG}")
    echo "[stage2] deepspeed=zero2 config=${STAGE2_DEEPSPEED_CONFIG} batch=${STAGE2_BATCH_SIZE}"
else
    ARGS+=(--no-deepspeed)
    echo "[stage2] deepspeed=off batch=${STAGE2_BATCH_SIZE}"
fi

torchrun \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${REPO_ROOT}/scripts/train_stage2.py" "${ARGS[@]}" "$@"
