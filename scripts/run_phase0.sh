#!/usr/bin/env bash
# Orchestrate Phase 0 feasibility pipeline end-to-end.
# Usage:
#   bash scripts/run_phase0.sh            # full pipeline
#   bash scripts/run_phase0.sh setup      # env only
#   bash scripts/run_phase0.sh download   # assets only
#   bash scripts/run_phase0.sh baseline   # baselines (needs retriever for rag/react)
#   bash scripts/run_phase0.sh smoke      # GRPO smoke only
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "${ROOT}/configs/env.sh"
STAGE="${1:-all}"

run_check() { bash "${ROOT}/scripts/00_check_env.sh"; }
run_setup() { bash "${ROOT}/scripts/01_setup_envs.sh"; }
run_download() { bash "${ROOT}/scripts/02_download_assets.sh"; }
run_prepare() { bash "${ROOT}/scripts/03_prepare_data.sh"; }
run_retriever() { bash "${ROOT}/scripts/04_start_retriever.sh"; }
run_baseline() { bash "${ROOT}/scripts/05_run_baseline.sh" all; }
run_smoke() { bash "${ROOT}/scripts/06_run_smoke_grpo.sh"; }

case "${STAGE}" in
  check) run_check ;;
  setup) run_setup ;;
  download) run_download ;;
  prepare) run_prepare ;;
  retriever) run_retriever ;;
  baseline) run_retriever; run_baseline ;;
  smoke) run_retriever; run_smoke ;;
  all)
    run_check
    run_setup
    run_download
    run_prepare
    run_retriever
    run_baseline
    run_smoke
    echo
    echo "[phase0] completed. Fill reports/feasibility_report.md with measured numbers."
    ;;
  *)
    echo "unknown stage: ${STAGE}"
    exit 1
    ;;
esac
