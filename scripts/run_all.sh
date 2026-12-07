#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

echo "[run_all] RUN_DATE=${RUN_DATE}"
echo "[run_all] student=${STUDENT_DIR}"
echo "[run_all] stage1=${STAGE1_DIR}"
echo "[run_all] stage2=${STAGE2_DIR}"
echo "[run_all] lm_eval=${LM_EVAL_DIR}"

bash "${SCRIPT_DIR}/run_prepare.sh"
if [ "${RUN_LR_TEST}" = "1" ]; then
    bash "${SCRIPT_DIR}/run_lr_range.sh"
fi
bash "${SCRIPT_DIR}/run_stage1.sh"
bash "${SCRIPT_DIR}/run_stage2.sh"
bash "${SCRIPT_DIR}/run_quick_eval.sh"
if [ "${RUN_LM_EVAL}" = "1" ]; then
    bash "${SCRIPT_DIR}/run_lm_eval.sh"
fi
