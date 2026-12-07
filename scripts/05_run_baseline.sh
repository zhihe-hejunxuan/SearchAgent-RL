#!/usr/bin/env bash
# Phase0 baselines:
#   direct / rag : lightweight HF baselines
#   e03|react    : official Search-R1 (w/o RL) harness (see scripts/05_run_e03.sh)
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${TRAIN_ENV_NAME}"

# Leave GPU 2/3 for retriever by default.
export CUDA_VISIBLE_DEVICES="${BASELINE_CUDA_VISIBLE_DEVICES:-0,1}"

MODE="${1:-all}"  # all | direct | rag | e03 | react(deprecated->e03)
EVAL_FILE="${2:-${PROCESSED_DATA_DIR}/phase0/test.parquet}"
OUT_DIR="${OUTPUT_DIR}/phase0/baseline_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

MODEL_PATH="${BASE_MODEL_PATH}"
if [[ ! -f "${MODEL_PATH}/config.json" ]]; then
  MODEL_PATH="${BASE_MODEL_NAME}"
fi

COMMON_ARGS=(
  --model "${MODEL_PATH}"
  --data "${EVAL_FILE}"
  --output-dir "${OUT_DIR}"
  --max-samples "${PHASE0_EVAL_SAMPLES}"
  --max-new-tokens 512
  --seed "${PHASE0_SEED}"
  --batch-size "${PHASE0_BATCH_SIZE}"
  --search-workers "${PHASE0_SEARCH_WORKERS}"
  --max-retries "${PHASE0_MAX_RETRIES}"
)

export PYTHONUNBUFFERED=1

run_one() {
  local name="$1"; shift
  echo "[baseline] running ${name} (batch_size=${PHASE0_BATCH_SIZE})"
  python -u "${PROJECT_ROOT}/src/eval/run_baseline.py" --method "${name}" "$@" \
    2>&1 | tee "${LOG_DIR}/baseline_${name}.log"
}

run_e03() {
  echo "[baseline] E03 uses official Search-R1 harness/prompt (not custom ReAct)"
  bash "${PROJECT_ROOT}/scripts/05_run_e03.sh" "${RAW_DATA_DIR}/nq_hotpotqa_train/test.parquet"
}

case "${MODE}" in
  direct)
    run_one direct "${COMMON_ARGS[@]}"
    ;;
  rag)
    run_one rag "${COMMON_ARGS[@]}" --search-url "${RETRIEVER_URL}" --topk "${RETRIEVER_TOPK}"
    ;;
  e03|react)
    run_e03
    ;;
  all)
    run_one direct "${COMMON_ARGS[@]}"
    run_one rag "${COMMON_ARGS[@]}" --search-url "${RETRIEVER_URL}" --topk "${RETRIEVER_TOPK}"
    run_e03
    ;;
  *)
    echo "usage: $0 [all|direct|rag|e03] [eval_parquet_for_direct_rag]"
    exit 1
    ;;
esac

echo "[baseline] outputs -> ${OUT_DIR} (E03 may write its own e03_* directory)"
