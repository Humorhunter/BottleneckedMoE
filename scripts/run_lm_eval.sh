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

echo "[lm-eval] stages='${EVAL_STAGES}' output=${LM_EVAL_DIR}"
echo "[lm-eval] tokenizer=${TOKENIZER}"
echo "[lm-eval] tasks=${LM_EVAL_TASKS} fewshot=${LM_EVAL_NUM_FEWSHOT} limit=${LM_EVAL_LIMIT:-full}"
echo "[lm-eval] HF_HOME=${HF_HOME}"
echo "[lm-eval] HF_HUB_CACHE=${HF_HUB_CACHE}"
echo "[lm-eval] HF_DATASETS_CACHE=${HF_DATASETS_CACHE}"
if ! [[ "${LM_EVAL_NUM_PROC}" =~ ^[0-9]+$ ]] || [ "${LM_EVAL_NUM_PROC}" -lt 1 ]; then
    echo "[lm-eval] ERROR: LM_EVAL_NUM_PROC must be a positive integer, got '${LM_EVAL_NUM_PROC}'." >&2
    exit 1
fi
if ! [[ "${LM_EVAL_STUDENT_BATCH_SIZE}" =~ ^[0-9]+$ ]] || [ "${LM_EVAL_STUDENT_BATCH_SIZE}" -lt 1 ]; then
    echo "[lm-eval] ERROR: LM_EVAL_STUDENT_BATCH_SIZE must be a positive integer, got '${LM_EVAL_STUDENT_BATCH_SIZE}'." >&2
    exit 1
fi

echo "[lm-eval] offline=${LM_EVAL_HF_OFFLINE} device=${LM_EVAL_DEVICE}"
echo "[lm-eval] num_proc=${LM_EVAL_NUM_PROC} batch_per_rank=${LM_EVAL_STUDENT_BATCH_SIZE} effective_ll_batch=$((LM_EVAL_NUM_PROC * LM_EVAL_STUDENT_BATCH_SIZE))"

if ! "${LM_EVAL_PYTHON}" -c "import lm_eval" >/dev/null 2>&1; then
    echo "[lm-eval] ERROR: lm-eval is not installed in this python env." >&2
    echo "[lm-eval] Install it (prefer a separate eval env): pip install lm-eval" >&2
    exit 1
fi
"${LM_EVAL_PYTHON}" -c "import lm_eval; print('[lm-eval] version=' + str(getattr(lm_eval, '__version__', 'unknown')))"

LIMIT_ARGS=()
if [ -n "${LM_EVAL_LIMIT}" ]; then
    LIMIT_ARGS+=(--limit "${LM_EVAL_LIMIT}")
fi

if [ "${LM_EVAL_NUM_PROC}" -gt 1 ]; then
    LAUNCH_CMD=(
        "${LM_EVAL_PYTHON}" -m torch.distributed.run
        --standalone
        --nproc_per_node "${LM_EVAL_NUM_PROC}"
    )
else
    LAUNCH_CMD=("${LM_EVAL_PYTHON}")
fi

for stage in ${EVAL_STAGES}; do
    model_dir="$(stage_model_dir "${stage}")"
    if [ ! -f "${model_dir}/student.pt" ]; then
        echo "[lm-eval] skip ${stage}: ${model_dir}/student.pt not found"
        continue
    fi
    output_dir="${LM_EVAL_DIR}/${stage}"
    mkdir -p "${output_dir}"
    echo "[lm-eval] === ${stage}: ${model_dir} -> ${output_dir} ==="

    STUDENT_ARGS=(
        --tokenizer "${TOKENIZER}"
        --student-dir "${model_dir}"
        --tasks "${LM_EVAL_TASKS}"
        --num-fewshot "${LM_EVAL_NUM_FEWSHOT}"
        --batch-size "${LM_EVAL_STUDENT_BATCH_SIZE}"
        --max-length "${SEQ_LEN}"
        --device "${LM_EVAL_DEVICE}"
        --output-path "${output_dir}"
    )
    if [ "${USE_MOE}" != "1" ]; then
        STUDENT_ARGS+=(--no-moe)
    fi
    if [ "${TRUST_REMOTE_CODE}" = "1" ]; then
        STUDENT_ARGS+=(--trust-remote-code)
    fi

    "${LAUNCH_CMD[@]}" "${REPO_ROOT}/scripts/lm_eval_student.py" "${STUDENT_ARGS[@]}" ${LIMIT_ARGS[@]+"${LIMIT_ARGS[@]}"}
done

STAGE_ARGS=()
for stage in ${EVAL_STAGES}; do
    STAGE_ARGS+=("${stage}")
done
"${LM_EVAL_PYTHON}" "${REPO_ROOT}/scripts/summarize_lm_eval.py" \
    --lm-eval-dir "${LM_EVAL_DIR}" \
    --output "${LM_EVAL_SUMMARY}" \
    --run-id "${RUN_ID}" \
    --stages "${STAGE_ARGS[@]}"
