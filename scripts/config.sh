#!/usr/bin/env bash
set -euo pipefail

export SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export PYTHON_BIN="${PYTHON_BIN:-python}"

export TEACHER="${TEACHER:-/home/rootroot/models/Qwen3-0.6B-Base}"
export TOKENIZER="${TOKENIZER:-${TEACHER}}"
export DATASET="${DATASET:-/data/fineweb-edu/sample/10BT}"
export DATASET_SPLIT="${DATASET_SPLIT:-train}"
export TEXT_KEY="${TEXT_KEY:-text}"
export MAX_SAMPLES="${MAX_SAMPLES:-}"
export DATA_MODE="${DATA_MODE:-direct}"
export SHUFFLE_BUFFER="${SHUFFLE_BUFFER:-10000}"

export DATA_ROOT="${DATA_ROOT:-/data/BottleneckMoE}"
export HF_HOME="${HF_HOME:-${DATA_ROOT}/hf_home}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${DATA_ROOT}/datasets}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"

export SWANLAB="${SWANLAB:-1}"
export SWANLAB_PROJECT_NAME="${SWANLAB_PROJECT_NAME:-BottleneckMoE}"
export SWANLAB_MODE="${SWANLAB_MODE:-online}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${DATA_ROOT}/swanlab}"

export SEQ_LEN="${SEQ_LEN:-1024}"
export BATCH_SIZE="${BATCH_SIZE:-4}"
export STAGE2_BATCH_SIZE="${STAGE2_BATCH_SIZE:-32}"
export NUM_WORKERS="${NUM_WORKERS:-4}"
export NUM_PROC="${NUM_PROC:-8}"
export DTYPE="${DTYPE:-bfloat16}"
export BF16="${BF16:-1}"

export NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
export NNODES="${NNODES:-1}"
export NODE_RANK="${NODE_RANK:-0}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29500}"
export SEED="${SEED:-42}"
export LOG_EVERY="${LOG_EVERY:-10}"

export OUTPUT_ROOT="${OUTPUT_ROOT:-${DATA_ROOT}/output}"

_latest_run_id() {
    local max=0 dir name value
    for dir in "${OUTPUT_ROOT}"/*; do
        [ -d "${dir}" ] || continue
        name="$(basename "${dir}")"
        case "${name}" in
            ''|*[!0-9]*) continue ;;
        esac
        value=$((10#${name}))
        if [ "${value}" -gt "${max}" ]; then
            max="${value}"
        fi
    done
    printf '%s' "${max}"
}

export LATEST_RUN_ID="$(_latest_run_id)"
export NEXT_RUN_ID=$((LATEST_RUN_ID + 1))
if [ -z "${RUN_ID:-}" ]; then
    if [ "${NEW_RUN:-0}" = "1" ]; then
        export RUN_ID="${NEXT_RUN_ID}"
    elif [ "${LATEST_RUN_ID}" -gt 0 ]; then
        export RUN_ID="${LATEST_RUN_ID}"
    else
        export RUN_ID=1
    fi
else
    export RUN_ID
fi
export RUN_DIR="${RUN_DIR:-${OUTPUT_ROOT}/${RUN_ID}}"
export PREPARE_DIR="${PREPARE_DIR:-${STUDENT_DIR:-${RUN_DIR}/prepare}}"
export STUDENT_DIR="${STUDENT_DIR:-${PREPARE_DIR}}"
export STAGE1_DIR="${STAGE1_DIR:-${RUN_DIR}/stage1}"
export STAGE2_DIR="${STAGE2_DIR:-${RUN_DIR}/stage2}"
export QUICK_EVAL_DIR="${QUICK_EVAL_DIR:-${RUN_DIR}/quick_eval}"
export LM_EVAL_DIR="${LM_EVAL_DIR:-${RUN_DIR}/lm_eval}"
export EVAL_STAGES="${EVAL_STAGES:-prepare stage1 stage2}"

export AUTO_BATCH_SIZE="${AUTO_BATCH_SIZE:-}"
export STAGE1_AUTO_BATCH_SIZE="${STAGE1_AUTO_BATCH_SIZE:-${AUTO_BATCH_SIZE:-0}}"
export STAGE2_AUTO_BATCH_SIZE="${STAGE2_AUTO_BATCH_SIZE:-${AUTO_BATCH_SIZE:-1}}"
export BATCH_PROBE_MIN="${BATCH_PROBE_MIN:-1}"
export BATCH_PROBE_MAX="${BATCH_PROBE_MAX:-2048}"
export BATCH_PROBE_MIN_DELTA="${BATCH_PROBE_MIN_DELTA:-16}"
export BATCH_PROBE_SAFETY="${BATCH_PROBE_SAFETY:-0.8}"
export BATCH_PROBE_DEVICE="${BATCH_PROBE_DEVICE:-cuda:0}"
export BATCH_PROBE_DIR="${BATCH_PROBE_DIR:-${RUN_DIR}/batch_probe}"

stage_model_dir() {
    case "$1" in
        prepare) printf '%s' "${PREPARE_DIR}" ;;
        stage1) printf '%s' "${STAGE1_DIR}" ;;
        stage2) printf '%s' "${STAGE2_DIR}" ;;
        *) return 1 ;;
    esac
}

export KEEP_GROUPS="${KEEP_GROUPS:-2}"
export NUM_EXPERTS="${NUM_EXPERTS:-8}"
export TOP_K="${TOP_K:-2}"
export GROUP_TARGET="${GROUP_TARGET:-block}"
export RIDGE="${RIDGE:-1e-4}"
export USE_NARROW_OPROJ="${USE_NARROW_OPROJ:-0}"
export CLOSED_LOOP="${CLOSED_LOOP:-1}"
export PREPARE_BATCHES="${PREPARE_BATCHES:-64}"
export FIT_BLOCK_BATCHES="${FIT_BLOCK_BATCHES:-16}"

export USE_MOE="${USE_MOE:-1}"
export TRAIN_ATTN="${TRAIN_ATTN:-0}"

export STAGE1_EPOCHS_PER_LAYER="${STAGE1_EPOCHS_PER_LAYER:-1}"
export STAGE1_MAX_STEPS_PER_LAYER="${STAGE1_MAX_STEPS_PER_LAYER:-}"
export STAGE1_BATCH_SIZE="${STAGE1_BATCH_SIZE:-512}"
export STAGE1_GRAD_ACCUM="${STAGE1_GRAD_ACCUM:-1}"
export STAGE1_LR="${STAGE1_LR:-3e-4}"
export STAGE1_LR_JSON="${STAGE1_LR_JSON:-}"
export STAGE1_LR_SCALE="${STAGE1_LR_SCALE:-1.0}"
export STAGE1_WARMUP_STEPS="${STAGE1_WARMUP_STEPS:-50}"
export STAGE1_WEIGHT_DECAY="${STAGE1_WEIGHT_DECAY:-0.0}"
export STAGE1_MAX_GRAD_NORM="${STAGE1_MAX_GRAD_NORM:-1.0}"
export STAGE1_FIT_BLOCK="${STAGE1_FIT_BLOCK:-0}"
export STAGE1_SAVE_EVERY="${STAGE1_SAVE_EVERY:-0}"

export RUN_LR_TEST="${RUN_LR_TEST:-0}"
export STAGE1_USE_LR_JSON="${STAGE1_USE_LR_JSON:-${RUN_LR_TEST}}"
export LR_TEST_MIN_LR="${LR_TEST_MIN_LR:-1e-6}"
export LR_TEST_MAX_LR="${LR_TEST_MAX_LR:-1e-2}"
export LR_TEST_STEPS="${LR_TEST_STEPS:-40}"
export LR_TEST_LAYERS="${LR_TEST_LAYERS:-}"
export LR_TEST_BATCH_SIZE="${LR_TEST_BATCH_SIZE:-16}"
export LR_TEST_LOSS_TOLERANCE="${LR_TEST_LOSS_TOLERANCE:-0.05}"
export LR_TEST_UPDATE_RATIO_LIMIT="${LR_TEST_UPDATE_RATIO_LIMIT:-0.05}"
export LR_TEST_OUTPUT="${LR_TEST_OUTPUT:-${RUN_DIR}/lr_recommendations.json}"

export STAGE2_EPOCHS="${STAGE2_EPOCHS:-1}"
export STAGE2_MAX_STEPS="${STAGE2_MAX_STEPS:-60000}"
export STAGE2_LR="${STAGE2_LR:-1e-4}"
export STAGE2_WARMUP_STEPS="${STAGE2_WARMUP_STEPS:-200}"
export STAGE2_WEIGHT_DECAY="${STAGE2_WEIGHT_DECAY:-0.0}"
export STAGE2_MAX_GRAD_NORM="${STAGE2_MAX_GRAD_NORM:-1.0}"
export STAGE2_TEMPERATURE="${STAGE2_TEMPERATURE:-1.0}"
export STAGE2_KL_CHUNK_TOKENS="${STAGE2_KL_CHUNK_TOKENS:-256}"
export STAGE2_ALPHA="${STAGE2_ALPHA:-0.5}"
export STAGE2_BETA="${STAGE2_BETA:-0.1}"
export STAGE2_HIDDEN_DECAY="${STAGE2_HIDDEN_DECAY:-1.0}"
export STAGE2_USE_DEEPSPEED="${STAGE2_USE_DEEPSPEED:-0}"
export STAGE2_DEEPSPEED_CONFIG="${STAGE2_DEEPSPEED_CONFIG:-${REPO_ROOT}/scripts/deepspeed/stage2_zero2.json}"

export TEACHER_STAGE2_DIR="${TEACHER_STAGE2_DIR:-${RUN_DIR}/teacher_stage2}"
export TEACHER_USE_DEEPSPEED="${TEACHER_USE_DEEPSPEED:-1}"
export TEACHER_DEEPSPEED_CONFIG="${TEACHER_DEEPSPEED_CONFIG:-${STAGE2_DEEPSPEED_CONFIG}}"

export EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-200}"
export EVAL_SYNC_EVERY="${EVAL_SYNC_EVERY:-50}"
export TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"

export RUN_LM_EVAL="${RUN_LM_EVAL:-1}"
export LM_EVAL_PYTHON="${LM_EVAL_PYTHON:-python}"
export LM_EVAL_TASKS="${LM_EVAL_TASKS:-hellaswag,arc_easy,arc_challenge,piqa,winogrande,boolq}"
export LM_EVAL_NUM_FEWSHOT="${LM_EVAL_NUM_FEWSHOT:-0}"
export LM_EVAL_TEACHER_BATCH_SIZE="${LM_EVAL_TEACHER_BATCH_SIZE:-auto}"
export LM_EVAL_NUM_PROC="${LM_EVAL_NUM_PROC:-${NPROC_PER_NODE:-8}}"
export LM_EVAL_STUDENT_BATCH_SIZE="${LM_EVAL_STUDENT_BATCH_SIZE:-32}"
export LM_EVAL_SUMMARY="${LM_EVAL_SUMMARY:-${RUN_DIR}/lm_eval_summary.json}"
export LM_EVAL_LIMIT="${LM_EVAL_LIMIT:-}"
export LM_EVAL_DEVICE="${LM_EVAL_DEVICE:-cuda}"
export LM_EVAL_HF_OFFLINE="${LM_EVAL_HF_OFFLINE:-0}"
