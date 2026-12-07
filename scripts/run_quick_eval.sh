#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

export TORCH_DIST_TIMEOUT_SECONDS="${TORCH_DIST_TIMEOUT_SECONDS:-3600}"
echo "[quick-eval] post-training sanity check (not a benchmark)"
echo "[quick-eval] stages='${EVAL_STAGES}' output=${QUICK_EVAL_DIR}"
echo "[quick-eval] max_batches=${EVAL_MAX_BATCHES:-all} sync_every=${EVAL_SYNC_EVERY} timeout=${TORCH_DIST_TIMEOUT_SECONDS}s"

for stage in ${EVAL_STAGES}; do
    model_dir="$(stage_model_dir "${stage}")"
    if [ ! -f "${model_dir}/student.pt" ]; then
        echo "[quick-eval] skip ${stage}: ${model_dir}/student.pt not found"
        continue
    fi
    output_dir="${QUICK_EVAL_DIR}/${stage}"
    mkdir -p "${output_dir}"
    echo "[quick-eval] === ${stage}: ${model_dir} -> ${output_dir} ==="

    ARGS=(
        --tokenizer "${TOKENIZER}"
        --student-dir "${model_dir}"
        --dataset "${DATASET}"
        --split "${DATASET_SPLIT}"
        --text-key "${TEXT_KEY}"
        --seq-len "${SEQ_LEN}"
        --batch-size "${BATCH_SIZE}"
        --num-workers "${NUM_WORKERS}"
        --num-proc "${NUM_PROC}"
        --shuffle-buffer "${SHUFFLE_BUFFER}"
        --sync-every "${EVAL_SYNC_EVERY}"
        --output-path "${output_dir}"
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
    if [ "${USE_MOE}" != "1" ]; then
        ARGS+=(--no-moe)
    fi
    if [ "${TRUST_REMOTE_CODE}" = "1" ]; then
        ARGS+=(--trust-remote-code)
    fi

    torchrun \
        --nnodes="${NNODES}" \
        --nproc_per_node="${NPROC_PER_NODE}" \
        --node_rank="${NODE_RANK}" \
        --master_addr="${MASTER_ADDR}" \
        --master_port="${MASTER_PORT}" \
        "${REPO_ROOT}/scripts/quick_eval.py" "${ARGS[@]}" "$@"
done
