#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

bash "${SCRIPT_DIR}/run_prepare.sh"
if [ "${RUN_LR_TEST}" = "1" ]; then
    bash "${SCRIPT_DIR}/run_lr_range.sh"
fi
bash "${SCRIPT_DIR}/run_stage1.sh"
bash "${SCRIPT_DIR}/run_stage2.sh"
bash "${SCRIPT_DIR}/run_eval.sh"
