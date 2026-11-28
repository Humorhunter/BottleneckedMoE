#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

bash "${SCRIPT_DIR}/run_prepare.sh"
bash "${SCRIPT_DIR}/run_stage1.sh"
bash "${SCRIPT_DIR}/run_stage2.sh"
bash "${SCRIPT_DIR}/run_eval.sh"
