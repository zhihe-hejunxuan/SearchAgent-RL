#!/usr/bin/env bash
# E04 GRPO smoke test — official Search-R1 veRL (method_e03_e04.md §13 step 06).
# Verifies: n_agent=5 group sampling, multi-turn retrieve, EM reward, state_masking, 1–few optimizer steps.
#
# GPU layout (default): train on 0,1 ; retriever already on 2,3.
# Usage:
#   bash scripts/06_run_e04_smoke.sh
#   nohup bash scripts/06_run_e04_smoke.sh > logs/e04_smoke_nohup.out 2>&1 &
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
source "${PROJECT_ROOT}/scripts/lib_e04_common.sh"

e04_activate_train_env
e04_require_retriever
e04_prepare_pythonpath

# Leave GPU 2,3 for retriever. Force train GPUs explicitly (do NOT inherit env.sh's 0,1,2,3).
# Previous smoke accidentally ran with a single visible GPU and crashed at clip_grad.
export E04_TRAIN_CUDA_VISIBLE_DEVICES="${E04_TRAIN_CUDA_VISIBLE_DEVICES:-0,1}"
export CUDA_VISIBLE_DEVICES="${E04_TRAIN_CUDA_VISIBLE_DEVICES}"

MODEL_PATH="$(e04_resolve_model)"
IFS='|' read -r TRAIN_FILE VAL_FILE <<<"$(e04_resolve_data)"
n_gpus="$(e04_count_train_gpus)"
ENGINE="$(e04_resolve_rollout_engine)"
if [[ "${n_gpus}" -lt 1 ]]; then
  echo "[e04-smoke] FATAL: n_gpus=${n_gpus} from CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'"
  exit 1
fi

# Small resource-limited smoke knobs (shared H20 node; GPU0/1 often partially occupied).
# Keep GRPO path intact; shrink batch/seq so update_actor fits.
TRAIN_BS="${E04_SMOKE_TRAIN_BS:-2}"
VAL_BS="${E04_SMOKE_VAL_BS:-2}"
MINI_BS="${E04_SMOKE_MINI_BS:-2}"
# CRITICAL: Search-R1 does micro_batch //= n_gpus in ActorRolloutRefWorker.
# MICRO_BS must be >= n_gpus (else log_prob/update split_size becomes 0).
MICRO_BS="${E04_SMOKE_MICRO_BS:-2}"
# Smoke default G=2 (full E04 keeps G=5). Override with E04_SMOKE_GROUP_SIZE.
GROUP_SIZE="${E04_SMOKE_GROUP_SIZE:-2}"
STEPS="${E04_SMOKE_STEPS:-2}"
TRAIN_NUM="${E04_SMOKE_TRAIN_NUM:-8}"
VAL_NUM="${E04_SMOKE_VAL_NUM:-4}"
# Shared H20 node: GPU0/1 often have ~35GB occupied by other users.
# Multi-turn packs obs into responses (dbg saw response_len~1287) → FSDP reduce OOM
# that previously surfaced as async "illegal memory access" under SDPA.
MAX_PROMPT_LEN="${E04_SMOKE_MAX_PROMPT_LEN:-1024}"
MAX_START_LEN="${E04_SMOKE_MAX_START_LEN:-512}"
MAX_RESP_LEN="${E04_SMOKE_MAX_RESP_LEN:-128}"
MAX_OBS_LEN="${E04_SMOKE_MAX_OBS_LEN:-128}"
MAX_TURNS="${E04_SMOKE_MAX_TURNS:-2}"
export SEARCH_R1_DISABLE_TORCH_COMPILE="${SEARCH_R1_DISABLE_TORCH_COMPILE:-1}"
# No flash_attn in env → default eager + math SDP (see fsdp_workers._select_attn_implementation).
export SEARCH_R1_ATTN_IMPLEMENTATION="${SEARCH_R1_ATTN_IMPLEMENTATION:-eager}"
export SEARCH_R1_FORCE_MATH_SDP="${SEARCH_R1_FORCE_MATH_SDP:-1}"
export SEARCH_R1_HF_DISABLE_FSDP_WRAP="${SEARCH_R1_HF_DISABLE_FSDP_WRAP:-1}"
export SEARCH_R1_DEBUG_CUDA="${SEARCH_R1_DEBUG_CUDA:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Optional: set E04_SMOKE_CUDA_LAUNCH_BLOCKING=1 to pin the true failing kernel (much slower).
if [[ "${E04_SMOKE_CUDA_LAUNCH_BLOCKING:-0}" == "1" ]]; then
  export CUDA_LAUNCH_BLOCKING=1
  export TORCH_USE_CUDA_DSA=1
  echo "[e04-smoke] CUDA_LAUNCH_BLOCKING=1 TORCH_USE_CUDA_DSA=1"
fi
# Default ON for smoke: HF rollout disables FSDP auto_wrap → large reduce_scatter buffers.
OFFLOAD="${E04_SMOKE_OFFLOAD:-true}"

# Guard: global micro batch must survive //= n_gpus
if [[ "${MICRO_BS}" -lt "${n_gpus}" ]]; then
  echo "[e04-smoke] bump MICRO_BS ${MICRO_BS} -> ${n_gpus} (required by Search-R1 //= n_gpus)"
  MICRO_BS="${n_gpus}"
fi
if [[ $((MINI_BS % MICRO_BS)) -ne 0 ]]; then
  echo "[e04-smoke] FATAL: MINI_BS=${MINI_BS} not divisible by MICRO_BS=${MICRO_BS}"
  exit 1
fi
if [[ $((TRAIN_BS % n_gpus)) -ne 0 ]]; then
  echo "[e04-smoke] FATAL: TRAIN_BS=${TRAIN_BS} not divisible by n_gpus=${n_gpus}"
  exit 1
fi

EXP_NAME="${E04_SMOKE_EXP_NAME:-e04_smoke_grpo_qwen25_3b_instruct}"
OUT="${OUTPUT_DIR}/phase0/${EXP_NAME}"
mkdir -p "${OUT}" "${LOG_DIR}"

echo "[e04-smoke] model=${MODEL_PATH}"
echo "[e04-smoke] train=${TRAIN_FILE}"
echo "[e04-smoke] val=${VAL_FILE}"
echo "[e04-smoke] E04_TRAIN_CUDA_VISIBLE_DEVICES=${E04_TRAIN_CUDA_VISIBLE_DEVICES}"
echo "[e04-smoke] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (n=${n_gpus}) group=${GROUP_SIZE} steps=${STEPS}"
echo "[e04-smoke] attn=${SEARCH_R1_ATTN_IMPLEMENTATION} force_math_sdp=${SEARCH_R1_FORCE_MATH_SDP} debug_cuda=${SEARCH_R1_DEBUG_CUDA}"
echo "[e04-smoke] seq: prompt=${MAX_PROMPT_LEN} start=${MAX_START_LEN} resp=${MAX_RESP_LEN} obs=${MAX_OBS_LEN}"
echo "[e04-smoke] rollout_engine=${ENGINE}"
echo "[e04-smoke] out=${OUT}"
echo "[e04-smoke] PYTHONPATH verl -> $(python -c 'import verl; print(verl.__file__)')"

cd "${SEARCH_R1_ROOT}"
python -u -m verl.trainer.main_ppo \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.train_data_num="${TRAIN_NUM}" \
  data.val_data_num="${VAL_NUM}" \
  data.train_batch_size="${TRAIN_BS}" \
  data.val_batch_size="${VAL_BS}" \
  data.max_prompt_length="${MAX_PROMPT_LEN}" \
  data.max_response_length="${MAX_RESP_LEN}" \
  data.max_start_length="${MAX_START_LEN}" \
  data.max_obs_length="${MAX_OBS_LEN}" \
  data.shuffle_train_dataloader=True \
  algorithm.adv_estimator=grpo \
  algorithm.no_think_rl=false \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.05 \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.state_masking=true \
  actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BS}" \
  actor_rollout_ref.actor.ppo_micro_batch_size="${MICRO_BS}" \
  actor_rollout_ref.actor.fsdp_config.param_offload="${OFFLOAD}" \
  actor_rollout_ref.actor.fsdp_config.grad_offload="${OFFLOAD}" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OFFLOAD}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size="${MICRO_BS}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.name="${ENGINE}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${E04_VLLM_GPU_MEM:-0.45}" \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.n_agent="${GROUP_SIZE}" \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.ref.log_prob_micro_batch_size="${MICRO_BS}" \
  actor_rollout_ref.ref.fsdp_config.param_offload="${OFFLOAD}" \
  trainer.logger="['console']" \
  +trainer.val_only=false \
  +trainer.val_before_train=false \
  trainer.default_hdfs_dir=null \
  trainer.n_gpus_per_node="${n_gpus}" \
  trainer.nnodes=1 \
  trainer.save_freq="${STEPS}" \
  trainer.test_freq="${STEPS}" \
  trainer.project_name=searchagent_rl_e04 \
  trainer.experiment_name="${EXP_NAME}" \
  trainer.total_epochs=1 \
  trainer.total_training_steps="${STEPS}" \
  trainer.default_local_dir="${OUT}" \
  max_turns="${MAX_TURNS}" \
  retriever.url="${RETRIEVER_URL}" \
  retriever.topk="${RETRIEVER_TOPK}" \
  2>&1 | tee "${LOG_DIR}/${EXP_NAME}.log"

echo "[e04-smoke] done -> ${OUT}"
echo "[e04-smoke] checklist: group=${GROUP_SIZE}, state_masking=true, top_p=1.0, max_turns=${MAX_TURNS}"
