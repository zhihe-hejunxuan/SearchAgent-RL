#!/usr/bin/env bash
# Launch local E5 + FAISS retrieval server. Uses RETRIEVER_CUDA_VISIBLE_DEVICES (default GPU 3).
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${RETRIEVER_ENV_NAME}"

INDEX_FILE="${RETRIEVAL_DIR}/e5_Flat.index"
CORPUS_FILE="${RETRIEVAL_DIR}/wiki-18.jsonl"
RETRIEVER_MODEL_PATH="${MODEL_DIR}/e5-base-v2"
if [[ ! -d "${RETRIEVER_MODEL_PATH}" ]]; then
  RETRIEVER_MODEL_PATH="${RETRIEVER_MODEL}"
fi

[[ -f "${INDEX_FILE}" ]] || { echo "missing index: ${INDEX_FILE}"; exit 1; }
[[ -f "${CORPUS_FILE}" ]] || { echo "missing corpus: ${CORPUS_FILE}"; exit 1; }

# Health check: if already up, skip.
if curl -sf "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/docs" >/dev/null 2>&1 \
   || curl -sf "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/" >/dev/null 2>&1; then
  echo "[retriever] already listening on ${RETRIEVER_HOST}:${RETRIEVER_PORT}"
  exit 0
fi

export CUDA_VISIBLE_DEVICES="${RETRIEVER_CUDA_VISIBLE_DEVICES}"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/retriever_server.log"
PID_FILE="${LOG_DIR}/retriever_server.pid"

echo "[retriever] starting on GPU ${CUDA_VISIBLE_DEVICES}, port ${RETRIEVER_PORT}"
echo "[retriever] index=${INDEX_FILE}"
echo "[retriever] corpus=${CORPUS_FILE}"
echo "[retriever] model=${RETRIEVER_MODEL_PATH}"

# Use single-GPU FAISS wrapper to avoid index_cpu_to_all_gpus OOM on shared nodes.
cd "${PROJECT_ROOT}"
nohup python "${PROJECT_ROOT}/scripts/retrieval_server_single_gpu.py" \
  --index_path "${INDEX_FILE}" \
  --corpus_path "${CORPUS_FILE}" \
  --topk "${RETRIEVER_TOPK}" \
  --retriever_name e5 \
  --retriever_model "${RETRIEVER_MODEL_PATH}" \
  --faiss_gpu \
  --port "${RETRIEVER_PORT}" \
  > "${LOG}" 2>&1 &

echo $! > "${PID_FILE}"
echo "[retriever] pid=$(cat "${PID_FILE}") log=${LOG}"

# Wait for readiness
for i in $(seq 1 60); do
  if curl -sf "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/docs" >/dev/null 2>&1; then
    echo "[retriever] ready"
    exit 0
  fi
  sleep 5
done

echo "[retriever] not ready after timeout; check ${LOG}"
tail -n 50 "${LOG}" || true
exit 1
