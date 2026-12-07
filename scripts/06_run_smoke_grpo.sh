#!/usr/bin/env bash
# DEPRECATED redirect: E04 smoke uses official Search-R1 veRL.
set -euo pipefail
echo "[deprecated] scripts/06_run_smoke_grpo.sh -> scripts/06_run_e04_smoke.sh" >&2
exec bash "$(cd "$(dirname "$0")" && pwd)/06_run_e04_smoke.sh" "$@"
