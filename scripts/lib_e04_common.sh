#!/usr/bin/env bash
# Shared helpers for E04 (Search-R1 official GRPO). Source after configs/env.sh.

e04_activate_train_env() {
  # Prefer E04_TRAIN_ENV_NAME (searchr1: vllm 0.6.3); fallback to TRAIN_ENV_NAME.
  # shellcheck disable=SC1091
  source "${CONDA_ROOT}/etc/profile.d/conda.sh"
  local env_name="${E04_TRAIN_ENV_NAME:-${TRAIN_ENV_NAME}}"
  if [[ ! -d "${CONDA_ROOT}/envs/${env_name}" ]]; then
    echo "[e04] conda env '${env_name}' missing; falling back to '${TRAIN_ENV_NAME}'"
    env_name="${TRAIN_ENV_NAME}"
  fi
  conda activate "${env_name}"
  echo "[e04] activated conda env=${env_name} python=$(command -v python)"
}

e04_require_retriever() {
  local start_hint="bash scripts/04_start_retriever_cpu.sh"
  if [[ "${RETRIEVER_BACKEND:-cpu}" == "gpu" ]]; then
    start_hint="bash scripts/04_start_retriever.sh"
  fi
  if ! curl -sf -m 5 "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/docs" >/dev/null; then
    echo "[e04] retriever not ready at ${RETRIEVER_URL} (backend=${RETRIEVER_BACKEND:-cpu})"
    echo "[e04] start: ${start_hint}"
    exit 1
  fi
  # Search-R1 client sends return_scores=true; match that in the healthcheck.
  local code
  code=$(curl -s -o /dev/null -w "%{http_code}" -m 120 \
    -X POST "${RETRIEVER_URL}" \
    -H 'Content-Type: application/json' \
    -d '{"queries":["e04 healthcheck"],"topk":1,"return_scores":true}')
  if [[ "${code}" != "200" ]]; then
    echo "[e04] /retrieve batch queries returned HTTP ${code}; restart: ${start_hint}"
    exit 1
  fi
  echo "[e04] retriever ok (${RETRIEVER_URL}, backend=${RETRIEVER_BACKEND:-cpu})"
}

e04_prepare_pythonpath() {
  # CRITICAL: prefer Search-R1's vendored verl over site-packages / verl-agent.
  export PYTHONPATH="${SEARCH_R1_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
  export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-XFORMERS}"
  export WANDB_MODE="${WANDB_MODE:-offline}"
  export PYTHONUNBUFFERED=1
}

e04_resolve_model() {
  local p="${BASE_MODEL_PATH}"
  if [[ -f "${p}/config.json" ]]; then
    echo "${p}"
  else
    echo "${BASE_MODEL_NAME}"
  fi
}

e04_resolve_data() {
  # MUST use official Search-R1 parquet (contains official prompt), not verl-agent rewritten phase0.
  local train="${E04_TRAIN_FILE:-${RAW_DATA_DIR}/nq_hotpotqa_train/train.parquet}"
  local val="${E04_VAL_FILE:-${RAW_DATA_DIR}/nq_hotpotqa_train/test.parquet}"
  [[ -f "${train}" ]] || { echo "[e04] missing train parquet: ${train}"; exit 1; }
  [[ -f "${val}" ]] || { echo "[e04] missing val parquet: ${val}"; exit 1; }
  echo "${train}|${val}"
}

e04_count_train_gpus() {
  # Train GPUs = all visible devices (caller should set CUDA_VISIBLE_DEVICES to train-only).
  awk -F',' '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}"
}

e04_resolve_rollout_engine() {
  # Search-R1 vendored vLLM shims only support 0.3.1/0.4.2/0.5.4/0.6.3.
  # verl-agent env ships vllm==0.11.0 → default to HF rollout (algorithm unchanged).
  local want="${E04_ROLLOUT_ENGINE:-auto}"
  if [[ "${want}" != "auto" ]]; then
    echo "${want}"
    return
  fi
  local ver
  ver="$(python - <<'PY'
import importlib.metadata as m
try:
    print(m.version("vllm"))
except Exception:
    print("none")
PY
)"
  # Some vllm 0.6.3 builds report __version__=dev but metadata is correct.
  case "${ver}" in
    0.3.1|0.4.2|0.5.4|0.6.3) echo "vllm" ;;
    *)
      echo "[e04] vllm==${ver} unsupported by Search-R1 shims -> rollout=hf" >&2
      echo "hf"
      ;;
  esac
}
