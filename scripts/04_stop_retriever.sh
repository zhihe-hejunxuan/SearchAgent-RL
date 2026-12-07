#!/usr/bin/env bash
# Stop GPU retriever only. For CPU service use scripts/04_stop_retriever_cpu.sh.
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
PID_FILE="${LOG_DIR}/retriever_server.pid"
if [[ -f "${PID_FILE}" ]]; then
  pid=$(cat "${PID_FILE}")
  if kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" || true
    echo "[retriever-gpu] stopped pid=${pid}"
  else
    echo "[retriever-gpu] stale pid file (${pid})"
  fi
  rm -f "${PID_FILE}"
fi
pkill -f "retrieval_server_single_gpu.py" 2>/dev/null || true
echo "[retriever-gpu] done (CPU retriever untouched)"
