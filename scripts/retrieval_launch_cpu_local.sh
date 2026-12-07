#!/usr/bin/env bash
# Local CPU retrieval service for Search-R1 (uses in-tree data/models).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "${PROJECT_ROOT}/configs/env.sh"

INDEX_PATH="${INDEX_PATH:-${RETRIEVAL_DIR}/e5_Flat.index}"
CORPUS_PATH="${CORPUS_PATH:-${RETRIEVAL_DIR}/wiki-18.jsonl}"
MODEL_PATH="${MODEL_PATH:-${MODEL_DIR}/e5-base-v2}"
SERVER_PY="${SERVER_PY:-${PROJECT_ROOT}/scripts/cpu_retriever/retrieval_server.py}"
PYTHON_BIN="${PYTHON_BIN:-${CONDA_ROOT}/envs/retriever/bin/python}"
PORT="${RETRIEVER_PORT:-8000}"
LOG_FILE="${LOG_DIR}/cpu_retriever/server.log"
PID_FILE="${LOG_DIR}/cpu_retriever/server.pid"

mkdir -p "${LOG_DIR}/cpu_retriever"

if [[ ! -f "${INDEX_PATH}" ]]; then
  echo "[error] missing index: ${INDEX_PATH}" >&2
  exit 1
fi
if [[ ! -f "${CORPUS_PATH}" ]]; then
  echo "[error] missing corpus: ${CORPUS_PATH}" >&2
  exit 1
fi
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "[error] missing model: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "[error] python not found: ${PYTHON_BIN}" >&2
  exit 1
fi

# Pure CPU path: hide any GPUs from this process.
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-64}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-64}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export RETRIEVAL_CPU_THREADS="${RETRIEVAL_CPU_THREADS:-64}"
export RETRIEVAL_BATCH_SIZE="${RETRIEVAL_BATCH_SIZE:-64}"
export RETRIEVER_PORT="${PORT}"
export TOKENIZERS_PARALLELISM=false
# Prefer a writable project-local cache. Shared /data5/hejx/hf_cache may be RO.
export HF_HOME="${CPU_RETRIEVER_HF_HOME:-${PROJECT_ROOT}/cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HUB_CACHE}}"
mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}"

cd "${PROJECT_ROOT}"

echo "[cpu-retriever] python=${PYTHON_BIN}"
echo "[cpu-retriever] index=${INDEX_PATH}"
echo "[cpu-retriever] corpus=${CORPUS_PATH}"
echo "[cpu-retriever] model=${MODEL_PATH}"
echo "[cpu-retriever] port=${PORT}"
echo "[cpu-retriever] threads=${RETRIEVAL_CPU_THREADS} batch=${RETRIEVAL_BATCH_SIZE}"
echo "[cpu-retriever] log=${LOG_FILE}"

exec "${PYTHON_BIN}" "${SERVER_PY}" \
  --index_path "${INDEX_PATH}" \
  --corpus_path "${CORPUS_PATH}" \
  --topk "${RETRIEVER_TOPK:-3}" \
  --retriever_name e5 \
  --retriever_model "${MODEL_PATH}" \
  --port "${PORT}"
