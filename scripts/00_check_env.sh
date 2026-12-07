#!/usr/bin/env bash
# Phase 0: hardware / software sanity check. Only reports GPU 0-3 status.
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"

REPORT="${REPORT_DIR}/env_check_$(date +%Y%m%d_%H%M%S).txt"
{
  echo "=== SearchAgent-RL Environment Check ==="
  echo "timestamp: $(date -Is)"
  echo "hostname: $(hostname)"
  echo "user: $(whoami)"
  echo
  echo "=== NVIDIA ==="
  nvidia-smi
  echo
  echo "=== Allowed GPUs (0-3) free memory ==="
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu --format=csv
  echo
  echo "=== Disk ==="
  df -h "${PROJECT_ROOT}" /data5/hejx || true
  echo
  echo "=== Memory ==="
  free -h
  echo
  echo "=== Conda ==="
  if [[ -x "${CONDA_ROOT}/bin/conda" ]]; then
    "${CONDA_ROOT}/bin/conda" --version
    "${CONDA_ROOT}/bin/conda" env list || true
  else
    echo "conda not found at ${CONDA_ROOT}"
  fi
  echo
  echo "=== Paths ==="
  ls -la "${PROJECT_ROOT}"
  echo
  echo "=== Key assets ==="
  for p in \
    "${BASE_MODEL_PATH}" \
    "${RETRIEVAL_DIR}/e5_Flat.index" \
    "${RETRIEVAL_DIR}/wiki-18.jsonl" \
    "${PROCESSED_DATA_DIR}/searchR1_processed_direct/train.parquet" \
    "${VERL_AGENT_ROOT}" \
    "${SEARCH_R1_ROOT}"; do
    if [[ -e "$p" ]]; then
      echo "[OK] $p"
    else
      echo "[MISSING] $p"
    fi
  done
} | tee "${REPORT}"

echo
echo "Wrote report: ${REPORT}"
