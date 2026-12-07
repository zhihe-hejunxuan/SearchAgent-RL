#!/usr/bin/env bash
# DEPRECATED redirect: E04 must use official Search-R1 (method_e03_e04.md), not verl-agent.
# Old verl-agent LoRA GRPO path rewrote prompts and is NOT comparable to E03.
set -euo pipefail
echo "[deprecated] scripts/phase1_train_grpo.sh -> use scripts/06_run_e04.sh" >&2
echo "[deprecated] smoke first: bash scripts/06_run_e04_smoke.sh" >&2
exec bash "$(cd "$(dirname "$0")" && pwd)/06_run_e04.sh" "$@"
