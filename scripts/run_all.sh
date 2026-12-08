#!/usr/bin/env bash
set -euo pipefail

export NEW_RUN="${NEW_RUN:-1}"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

echo "[run_all] RUN_ID=${RUN_ID} RUN_DIR=${RUN_DIR}"
echo "[run_all] prepare=${PREPARE_DIR}"
echo "[run_all] stage1=${STAGE1_DIR}"
echo "[run_all] stage2=${STAGE2_DIR}"
echo "[run_all] quick_eval=${QUICK_EVAL_DIR}"
echo "[run_all] lm_eval=${LM_EVAL_DIR}"
echo "[run_all] stage1_auto_batch=${STAGE1_AUTO_BATCH_SIZE} stage2_auto_batch=${STAGE2_AUTO_BATCH_SIZE} stage2_batch=${STAGE2_BATCH_SIZE} stage2_deepspeed=${STAGE2_USE_DEEPSPEED} probe_max=${BATCH_PROBE_MAX}"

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
