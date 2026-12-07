#!/usr/bin/env bash
set -euo pipefail

RUN_ID_WAS_SET="${RUN_ID:-}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

# Standalone teacher eval: by default attach to the latest numeric run.
if [ -z "${RUN_ID_WAS_SET}" ] && [ "${LATEST_RUN_ID}" -gt 0 ]; then
    export RUN_ID="${LATEST_RUN_ID}"
    export RUN_DIR="${OUTPUT_ROOT}/${RUN_ID}"
    export QUICK_EVAL_DIR="${RUN_DIR}/quick_eval"
    export LM_EVAL_DIR="${RUN_DIR}/lm_eval"
fi

export TORCH_DIST_TIMEOUT_SECONDS="${TORCH_DIST_TIMEOUT_SECONDS:-3600}"
echo "[teacher-eval] teacher=${TEACHER}"
echo "[teacher-eval] run=${RUN_DIR}"
echo "[teacher-eval] quick_eval=${QUICK_EVAL_DIR}/teacher"
echo "[teacher-eval] lm_eval=${LM_EVAL_DIR}/teacher"

if [ "${EVAL_TEACHER_QUICK:-1}" = "1" ]; then
    mkdir -p "${QUICK_EVAL_DIR}/teacher"
    ARGS=(
        --teacher
        --tokenizer "${TEACHER}"
        --dataset "${DATASET}"
        --split "${DATASET_SPLIT}"
        --text-key "${TEXT_KEY}"
        --seq-len "${SEQ_LEN}"
        --batch-size "${BATCH_SIZE}"
        --num-workers "${NUM_WORKERS}"
        --num-proc "${NUM_PROC}"
        --shuffle-buffer "${SHUFFLE_BUFFER}"
        --sync-every "${EVAL_SYNC_EVERY}"
        --dtype "${DTYPE}"
        --output-path "${QUICK_EVAL_DIR}/teacher"
    )
    if [ -n "${MAX_SAMPLES}" ]; then
        ARGS+=(--max-samples "${MAX_SAMPLES}")
    fi
    if [ -n "${EVAL_MAX_BATCHES}" ]; then
        ARGS+=(--max-batches "${EVAL_MAX_BATCHES}")
    fi
    if [ "${DATA_MODE}" = "streaming" ]; then
        ARGS+=(--streaming)
    fi
    if [ "${TRUST_REMOTE_CODE}" = "1" ]; then
        ARGS+=(--trust-remote-code)
    fi

    echo "[teacher-eval] === quick_eval ==="
    torchrun \
        --nnodes="${NNODES}" \
        --nproc_per_node="${NPROC_PER_NODE}" \
        --node_rank="${NODE_RANK}" \
        --master_addr="${MASTER_ADDR}" \
        --master_port="${MASTER_PORT}" \
        "${REPO_ROOT}/scripts/quick_eval.py" "${ARGS[@]}" "$@"
fi

if [ "${EVAL_TEACHER_LM:-1}" = "1" ]; then
    export HF_HOME="${HF_HOME}"
    export HF_HUB_CACHE="${HF_HUB_CACHE}"
    export HF_DATASETS_CACHE="${HF_DATASETS_CACHE}"
    export HF_HUB_OFFLINE="${LM_EVAL_HF_OFFLINE}"
    export HF_DATASETS_OFFLINE="${LM_EVAL_HF_OFFLINE}"
    export TRANSFORMERS_OFFLINE="${LM_EVAL_HF_OFFLINE}"

    if ! "${LM_EVAL_PYTHON}" -c "import lm_eval" >/dev/null 2>&1; then
        echo "[teacher-eval] ERROR: lm-eval is not installed in this python env." >&2
        exit 1
    fi
    "${LM_EVAL_PYTHON}" -c "import lm_eval; print('[teacher-eval] lm-eval version=' + str(getattr(lm_eval, '__version__', 'unknown')))"

    mkdir -p "${LM_EVAL_DIR}/teacher"
    LIMIT_ARGS=()
    if [ -n "${LM_EVAL_LIMIT}" ]; then
        LIMIT_ARGS+=(--limit "${LM_EVAL_LIMIT}")
    fi
    MODEL_ARGS="pretrained=${TEACHER},dtype=bfloat16"
    if [ "${TRUST_REMOTE_CODE}" = "1" ]; then
        MODEL_ARGS="${MODEL_ARGS},trust_remote_code=True"
    fi

    echo "[teacher-eval] === lm_eval ==="
    "${LM_EVAL_PYTHON}" -m lm_eval \
        --model hf \
        --model_args "${MODEL_ARGS}" \
        --tasks "${LM_EVAL_TASKS}" \
        --num_fewshot "${LM_EVAL_NUM_FEWSHOT}" \
        --batch_size "${LM_EVAL_TEACHER_BATCH_SIZE}" \
        --device "${LM_EVAL_DEVICE}" \
        --output_path "${LM_EVAL_DIR}/teacher/results.json" \
        ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
fi
