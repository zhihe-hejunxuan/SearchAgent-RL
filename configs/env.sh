#!/usr/bin/env bash
# Shared environment variables for SearchAgent-RL experiments.
# Usage: source configs/env.sh

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PROJECT_ROOT

# Default visible set for ad-hoc tools; E04 overrides via E04_TRAIN_CUDA_VISIBLE_DEVICES.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3,4,5,6,7}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# Local conda / data / cache roots (keep everything under /data5/hejx)
export CONDA_ROOT="${CONDA_ROOT:-/data5/hejx/envs/miniconda3}"
export TRAIN_ENV_NAME="${TRAIN_ENV_NAME:-verl-agent}"
# E04 Search-R1 needs vllm<=0.6.3; dedicated env (torch2.4+vllm0.6.3). Falls back to TRAIN_ENV_NAME.
export E04_TRAIN_ENV_NAME="${E04_TRAIN_ENV_NAME:-searchr1}"
export RETRIEVER_ENV_NAME="${RETRIEVER_ENV_NAME:-retriever}"

export DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export RAW_DATA_DIR="${RAW_DATA_DIR:-${DATA_ROOT}/raw}"
export PROCESSED_DATA_DIR="${PROCESSED_DATA_DIR:-${DATA_ROOT}/processed}"
export RETRIEVAL_DIR="${RETRIEVAL_DIR:-${DATA_ROOT}/retrieval/wiki18_e5}"
export MODEL_DIR="${MODEL_DIR:-${PROJECT_ROOT}/models}"
export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs}"
export LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/logs}"
export REPORT_DIR="${REPORT_DIR:-${PROJECT_ROOT}/reports}"

export HF_HOME="${HF_HOME:-/data5/hejx/hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/hub}"
# huggingface.co is often unreachable on this cluster; default to mirror.
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export WANDB_DIR="${WANDB_DIR:-${OUTPUT_DIR}/wandb}"
export WANDB_MODE="${WANDB_MODE:-offline}"

# Default model for Phase 0
export BASE_MODEL_NAME="${BASE_MODEL_NAME:-Qwen/Qwen2.5-3B-Instruct}"
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-${MODEL_DIR}/Qwen2.5-3B-Instruct}"

# Retrieval server
export RETRIEVER_HOST="${RETRIEVER_HOST:-127.0.0.1}"
export RETRIEVER_PORT="${RETRIEVER_PORT:-8000}"
export RETRIEVER_URL="http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/retrieve"
export RETRIEVER_TOPK="${RETRIEVER_TOPK:-3}"
export RETRIEVER_MODEL="${RETRIEVER_MODEL:-intfloat/e5-base-v2}"
# Legacy GPU retriever placement (unused when CPU retriever is active).
export RETRIEVER_CUDA_VISIBLE_DEVICES="${RETRIEVER_CUDA_VISIBLE_DEVICES:-1,3}"
# cpu|gpu — prefer GPU Flat on RETRIEVER_CUDA_VISIBLE_DEVICES (default GPU3).
export RETRIEVER_BACKEND="${RETRIEVER_BACKEND:-gpu}"

# Phase 0 smoke defaults
export PHASE0_TRAIN_SAMPLES="${PHASE0_TRAIN_SAMPLES:-256}"
export PHASE0_EVAL_SAMPLES="${PHASE0_EVAL_SAMPLES:-128}"
export PHASE0_GROUP_SIZE="${PHASE0_GROUP_SIZE:-4}"
export PHASE0_MAX_TURNS="${PHASE0_MAX_TURNS:-4}"
export PHASE0_SEED="${PHASE0_SEED:-42}"
# Concurrent eval: HF generate batch size + retrieve thread pool (singular API fallback)
export PHASE0_BATCH_SIZE="${PHASE0_BATCH_SIZE:-8}"
export PHASE0_SEARCH_WORKERS="${PHASE0_SEARCH_WORKERS:-8}"
# Retries only for concurrency-induced retrieve / LLM (CUDA/timeout) failures
export PHASE0_MAX_RETRIES="${PHASE0_MAX_RETRIES:-3}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"

# E04 Search-R1 GRPO (official Search-R1 veRL; see method_e03_e04.md)
# CPU retriever frees GPU 2/3; train on freer pair 2,7 by default and push vLLM mem util.
export E04_TRAIN_CUDA_VISIBLE_DEVICES="${E04_TRAIN_CUDA_VISIBLE_DEVICES:-2,4,5,6,7}"
export E04_GROUP_SIZE="${E04_GROUP_SIZE:-5}"
# MICRO must be >= n_gpus (Search-R1 does micro //= n_gpus).
export E04_TRAIN_BS="${E04_TRAIN_BS:-60}"
export E04_VAL_BS="${E04_VAL_BS:-60}"
export E04_MINI_BS="${E04_MINI_BS:-30}"
export E04_MICRO_BS="${E04_MICRO_BS:-15}"
export E04_LOGPROB_BS="${E04_LOGPROB_BS:-40}"
export E04_STEPS="${E04_STEPS:-500}"
export E04_SAVE_FREQ="${E04_SAVE_FREQ:-5}"
# Leave headroom for compute_log_prob/update; MICRO=8 needs less peak than 16.
export E04_VLLM_GPU_MEM="${E04_VLLM_GPU_MEM:-0.48}"
export E04_PARAM_OFFLOAD="${E04_PARAM_OFFLOAD:-false}"
export E04_GRAD_OFFLOAD="${E04_GRAD_OFFLOAD:-false}"
export E04_OPTIMIZER_OFFLOAD="${E04_OPTIMIZER_OFFLOAD:-true}"
export E04_REMOVE_PADDING="${E04_REMOVE_PADDING:-True}"
export SEARCH_R1_ATTN_IMPLEMENTATION="${SEARCH_R1_ATTN_IMPLEMENTATION:-flash_attention_2}"
export SEARCH_R1_FORCE_MATH_SDP="${SEARCH_R1_FORCE_MATH_SDP:-0}"
export E04_VAL_BEFORE_TRAIN="${E04_VAL_BEFORE_TRAIN:-false}"
# auto|vllm|hf — Search-R1 only supports vendored vllm 0.3.1/0.4.2/0.5.4/0.6.3;
# searchr1 env has vllm 0.6.3 (+ fixed cublas) → auto selects vllm.
export E04_ROLLOUT_ENGINE="${E04_ROLLOUT_ENGINE:-auto}"
# Official parquet (contains Search-R1 prompts). Do NOT point at processed/phase0.
export E04_TRAIN_FILE="${E04_TRAIN_FILE:-${RAW_DATA_DIR}/nq_hotpotqa_train/train.parquet}"
export E04_VAL_FILE="${E04_VAL_FILE:-${RAW_DATA_DIR}/nq_hotpotqa_train/test.parquet}"

# Third-party code
export VERL_AGENT_ROOT="${VERL_AGENT_ROOT:-${PROJECT_ROOT}/third_party/verl-agent}"
export SEARCH_R1_ROOT="${SEARCH_R1_ROOT:-${PROJECT_ROOT}/third_party/Search-R1}"

mkdir -p \
  "${RAW_DATA_DIR}" \
  "${PROCESSED_DATA_DIR}" \
  "${RETRIEVAL_DIR}" \
  "${MODEL_DIR}" \
  "${OUTPUT_DIR}" \
  "${LOG_DIR}" \
  "${REPORT_DIR}" \
  "${HF_HOME}" \
  "${WANDB_DIR}"

# Helper: activate conda env without relying on shell init.
activate_conda_env() {
  local env_name="$1"
  # shellcheck disable=SC1091
  source "${CONDA_ROOT}/etc/profile.d/conda.sh"
  conda activate "${env_name}"
}

echo "[env] PROJECT_ROOT=${PROJECT_ROOT}"
echo "[env] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[env] BASE_MODEL=${BASE_MODEL_PATH}"
echo "[env] RETRIEVER_URL=${RETRIEVER_URL}"
