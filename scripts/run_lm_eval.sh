#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

# lm-eval downloads benchmarks through HF datasets; keep every cache under
# DATA_ROOT (i.e. /data/...), never the default ~/.cache.
export HF_HOME="${HF_HOME}"
export HF_HUB_CACHE="${HF_HUB_CACHE}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE}"
export HF_HUB_OFFLINE="${LM_EVAL_HF_OFFLINE}"
export HF_DATASETS_OFFLINE="${LM_EVAL_HF_OFFLINE}"
export TRANSFORMERS_OFFLINE="${LM_EVAL_HF_OFFLINE}"

echo "[lm-eval] student=${STAGE2_DIR}"
echo "[lm-eval] output=${LM_EVAL_DIR}"
echo "[lm-eval] tasks=${LM_EVAL_TASKS} fewshot=${LM_EVAL_NUM_FEWSHOT} limit=${LM_EVAL_LIMIT:-full}"
echo "[lm-eval] HF_HOME=${HF_HOME}"
echo "[lm-eval] HF_HUB_CACHE=${HF_HUB_CACHE}"
echo "[lm-eval] HF_DATASETS_CACHE=${HF_DATASETS_CACHE}"
echo "[lm-eval] offline=${LM_EVAL_HF_OFFLINE} device=${LM_EVAL_DEVICE}"

if ! "${LM_EVAL_PYTHON}" -c "import lm_eval" >/dev/null 2>&1; then
    echo "[lm-eval] ERROR: lm-eval is not installed in this python env." >&2
    echo "[lm-eval] Install it (prefer a separate eval env): pip install lm-eval" >&2
    exit 1
fi
"${LM_EVAL_PYTHON}" -c "import lm_eval; print('[lm-eval] version=' + str(getattr(lm_eval, '__version__', 'unknown')))"

if [ -n "${LM_EVAL_BIN}" ]; then
    read -r -a LM_EVAL_CMD <<< "${LM_EVAL_BIN}"
else
    LM_EVAL_CMD=(lm_eval)
fi

if ! command -v "${LM_EVAL_CMD[0]}" >/dev/null 2>&1; then
    echo "[lm-eval] ERROR: command '${LM_EVAL_CMD[0]}' not found." >&2
    echo "[lm-eval] Set LM_EVAL_BIN='python -m lm_eval' if the console script is missing." >&2
    exit 1
fi

mkdir -p "${LM_EVAL_DIR}/teacher" "${LM_EVAL_DIR}/student"

LIMIT_ARGS=()
if [ -n "${LM_EVAL_LIMIT}" ]; then
    LIMIT_ARGS+=(--limit "${LM_EVAL_LIMIT}")
fi

TEACHER_MODEL_ARGS="pretrained=${TEACHER},dtype=bfloat16"
if [ "${TRUST_REMOTE_CODE}" = "1" ]; then
    TEACHER_MODEL_ARGS="${TEACHER_MODEL_ARGS},trust_remote_code=True"
fi
if [ "${USE_MOE}" != "1" ]; then
    echo "[lm-eval] WARNING: USE_MOE=0 affects only the student wrapper; teacher is unchanged."
fi

echo "[lm-eval] === teacher (hf) ==="
"${LM_EVAL_CMD[@]}" \
    --model hf \
    --model_args "${TEACHER_MODEL_ARGS}" \
    --tasks "${LM_EVAL_TASKS}" \
    --num_fewshot "${LM_EVAL_NUM_FEWSHOT}" \
    --batch_size "${LM_EVAL_TEACHER_BATCH_SIZE}" \
    --device "${LM_EVAL_DEVICE}" \
    --output_path "${LM_EVAL_DIR}/teacher/results.json" \
    ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}

STUDENT_ARGS=(
    --teacher "${TEACHER}"
    --student-dir "${STAGE2_DIR}"
    --tasks "${LM_EVAL_TASKS}"
    --num-fewshot "${LM_EVAL_NUM_FEWSHOT}"
    --batch-size "${LM_EVAL_STUDENT_BATCH_SIZE}"
    --max-length "${SEQ_LEN}"
    --device "${LM_EVAL_DEVICE}"
    --output-path "${LM_EVAL_DIR}/student"
)
if [ "${USE_MOE}" != "1" ]; then
    STUDENT_ARGS+=(--no-moe)
fi
if [ "${TRUST_REMOTE_CODE}" = "1" ]; then
    STUDENT_ARGS+=(--trust-remote-code)
fi

echo "[lm-eval] === student (custom) ==="
"${LM_EVAL_PYTHON}" "${REPO_ROOT}/scripts/lm_eval_student.py" "${STUDENT_ARGS[@]}" ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}

"${LM_EVAL_PYTHON}" "${REPO_ROOT}/scripts/summarize_lm_eval.py" \
    --teacher "${LM_EVAL_DIR}/teacher" \
    --student "${LM_EVAL_DIR}/student"
