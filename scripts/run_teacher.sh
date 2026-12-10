#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

if [ -z "${TEACHER_BATCH_SIZE:-}" ]; then
    BATCH_JSON="${BATCH_PROBE_DIR}/stage2.json"
    if [ "${STAGE2_AUTO_BATCH_SIZE}" = "1" ] && [ -f "${BATCH_JSON}" ]; then
        TEACHER_BATCH_SIZE="$("${PYTHON_BIN}" -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["recommended_batch_size"]))' "${BATCH_JSON}")"
    else
        TEACHER_BATCH_SIZE="${STAGE2_BATCH_SIZE}"
    fi
fi
export TEACHER_BATCH_SIZE

echo "[teacher] teacher=${TEACHER} output=${TEACHER_STAGE2_DIR}"
echo "[teacher] TEACHER_BATCH_SIZE=${TEACHER_BATCH_SIZE} NPROC_PER_NODE=${NPROC_PER_NODE} SEQ_LEN=${SEQ_LEN}"
echo "[teacher] effective sequences/step=$((TEACHER_BATCH_SIZE * NPROC_PER_NODE)), tokens/step=$((TEACHER_BATCH_SIZE * SEQ_LEN * NPROC_PER_NODE))"
echo "[teacher] loss=ce_only epochs=${STAGE2_EPOCHS} max_steps=${STAGE2_MAX_STEPS}"

ARGS=(
    --teacher "${TEACHER}"
    --dataset "${DATASET}"
    --split "${DATASET_SPLIT}"
    --text-key "${TEXT_KEY}"
    --output-dir "${TEACHER_STAGE2_DIR}"
    --seq-len "${SEQ_LEN}"
    --batch-size "${TEACHER_BATCH_SIZE}"
    --num-workers "${NUM_WORKERS}"
    --num-proc "${NUM_PROC}"
    --epochs "${STAGE2_EPOCHS}"
    --lr "${STAGE2_LR}"
    --warmup-steps "${STAGE2_WARMUP_STEPS}"
    --weight-decay "${STAGE2_WEIGHT_DECAY}"
    --max-grad-norm "${STAGE2_MAX_GRAD_NORM}"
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
if [ "${TRUST_REMOTE_CODE}" = "1" ]; then
    ARGS+=(--trust-remote-code)
fi
if [ "${TEACHER_USE_DEEPSPEED}" = "1" ]; then
    if [ ! -f "${TEACHER_DEEPSPEED_CONFIG}" ]; then
        echo "[teacher] ERROR: DeepSpeed config not found: ${TEACHER_DEEPSPEED_CONFIG}" >&2
        exit 1
    fi
    ARGS+=(--deepspeed-config "${TEACHER_DEEPSPEED_CONFIG}")
    echo "[teacher] deepspeed=zero2 config=${TEACHER_DEEPSPEED_CONFIG}"
else
    ARGS+=(--no-deepspeed)
    echo "[teacher] deepspeed=off"
fi

torchrun \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${NODE_RANK}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    "${REPO_ROOT}/scripts/train_teacher.py" "${ARGS[@]}" "$@"
