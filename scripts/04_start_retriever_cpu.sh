#!/usr/bin/env bash
# Start local CPU retrieval service (background).
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck disable=SC1091
source "${PROJECT_ROOT}/configs/env.sh"

LOG_FILE="${LOG_DIR}/cpu_retriever/server.log"
PID_FILE="${LOG_DIR}/cpu_retriever/server.pid"
PORT="${RETRIEVER_PORT:-8000}"

mkdir -p "${LOG_DIR}/cpu_retriever"

if [[ -f "${PID_FILE}" ]]; then
  old_pid="$(cat "${PID_FILE}" || true)"
  if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
    echo "[cpu-retriever] already running pid=${old_pid}"
    exit 0
  fi
fi

# Stop stale GPU retriever occupying the same port if present.
if command -v ss >/dev/null 2>&1; then
  if ss -lntp 2>/dev/null | grep -q ":${PORT} "; then
    echo "[cpu-retriever] port ${PORT} busy; attempting to free it"
    pkill -f "retrieval_server_single_gpu.py" 2>/dev/null || true
    pkill -f "scripts/cpu_retriever/retrieval_server.py" 2>/dev/null || true
    sleep 2
  fi
fi

nohup bash "${PROJECT_ROOT}/scripts/retrieval_launch_cpu_local.sh" \
  >"${LOG_FILE}" 2>&1 &
echo $! >"${PID_FILE}"
echo "[cpu-retriever] started pid=$(cat "${PID_FILE}") log=${LOG_FILE}"
echo "[cpu-retriever] waiting for index/model load (may take several minutes)..."
