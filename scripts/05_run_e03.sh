#!/usr/bin/env bash
# E03: Search-R1 (w/o RL) — official prompt + official harness behavior.
# Requires retrieval server already running (scripts/04_start_retriever.sh).
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${TRAIN_ENV_NAME}"

# Retriever occupies GPU 2,3 by default; use 0,1 for E03.
export CUDA_VISIBLE_DEVICES="${BASELINE_CUDA_VISIBLE_DEVICES:-0,1}"

MODEL_PATH="${BASE_MODEL_PATH}"
[[ -f "${MODEL_PATH}/config.json" ]] || MODEL_PATH="${BASE_MODEL_NAME}"

# MUST use official Search-R1 prompts (raw parquet), not verl-agent rewritten prompts.
EVAL_FILE="${1:-${RAW_DATA_DIR}/nq_hotpotqa_train/test.parquet}"
OUT_DIR="${OUTPUT_DIR}/phase0/e03_$(date +%Y%m%d_%H%M%S)"
mkdir -p "${OUT_DIR}" "${LOG_DIR}"

if [[ ! -f "${EVAL_FILE}" ]]; then
  echo "[e03] missing eval file: ${EVAL_FILE}"
  exit 1
fi

if ! curl -sf -m 3 "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/docs" >/dev/null; then
  echo "[e03] retriever not ready at ${RETRIEVER_URL}; start scripts/04_start_retriever.sh first"
  exit 1
fi

echo "[e03] model=${MODEL_PATH}"
echo "[e03] data=${EVAL_FILE}"
echo "[e03] out=${OUT_DIR}"
echo "[e03] gpus=${CUDA_VISIBLE_DEVICES}"
echo "[e03] batch_size=${PHASE0_BATCH_SIZE} search_workers=${PHASE0_SEARCH_WORKERS} max_retries=${PHASE0_MAX_RETRIES}"

export PYTHONUNBUFFERED=1
python -u "${PROJECT_ROOT}/src/eval/run_e03.py" \
  --model "${MODEL_PATH}" \
  --data "${EVAL_FILE}" \
  --output-dir "${OUT_DIR}" \
  --max-samples "${PHASE0_EVAL_SAMPLES}" \
  --seed "${PHASE0_SEED}" \
  --search-url "${RETRIEVER_URL}" \
  --topk "${RETRIEVER_TOPK}" \
  --max-turns "${PHASE0_MAX_TURNS}" \
  --max-response-length 500 \
  --max-obs-length 500 \
  --batch-size "${PHASE0_BATCH_SIZE}" \
  --search-workers "${PHASE0_SEARCH_WORKERS}" \
  --max-retries "${PHASE0_MAX_RETRIES}" \
  2>&1 | tee "${LOG_DIR}/e03_searchr1_wo_rl.log"

echo "[e03] done -> ${OUT_DIR}"
