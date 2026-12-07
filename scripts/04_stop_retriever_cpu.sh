#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_FILE="${PROJECT_ROOT}/logs/cpu_retriever/server.pid"

if [[ -f "${PID_FILE}" ]]; then
  pid="$(cat "${PID_FILE}" || true)"
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}" || true
    sleep 2
    kill -9 "${pid}" 2>/dev/null || true
    echo "[cpu-retriever] stopped pid=${pid}"
  else
    echo "[cpu-retriever] stale pid file"
  fi
  rm -f "${PID_FILE}"
fi

pkill -f "scripts/cpu_retriever/retrieval_server.py" 2>/dev/null || true
echo "[cpu-retriever] done"
