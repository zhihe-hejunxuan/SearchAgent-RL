#!/usr/bin/env bash
# E04: Search-R1 (GRPO) — official Search-R1 veRL + v0.2 recipe (method_e03_e04.md §9–§12).
#
# Core algorithm knobs match the paper / v0.2 script:
#   GRPO, G=5 (n_agent), EM reward, state_masking, KL low_var_kl=0.001,
#   lr=1e-6, warmup=0.285, max_turns=4, top_p=1.0, temperature=1.0, clip=0.2
#
# Engineering: train GPUs via E04_TRAIN_CUDA_VISIBLE_DEVICES; FSDP offload tunable
# via E04_PARAM/GRAD/OPTIMIZER_OFFLOAD (default: optimizer-only for speed).
#
# Usage:
#   bash scripts/06_run_e04.sh
#   E04_TRAIN_BS=32 E04_STEPS=100 bash scripts/06_run_e04.sh
#   nohup bash scripts/06_run_e04.sh > logs/e04_nohup.out 2>&1 &
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
source "${PROJECT_ROOT}/scripts/lib_e04_common.sh"

e04_activate_train_env
e04_require_retriever
e04_prepare_pythonpath

# Train GPUs only (do not inherit a broad CUDA_VISIBLE_DEVICES). Default 2,7 (CPU retriever).
export E04_TRAIN_CUDA_VISIBLE_DEVICES="${E04_TRAIN_CUDA_VISIBLE_DEVICES:-2,7}"
export CUDA_VISIBLE_DEVICES="${E04_TRAIN_CUDA_VISIBLE_DEVICES}"
# Prefer flash_attn when available (override with SEARCH_R1_ATTN_IMPLEMENTATION=eager if unstable).
export SEARCH_R1_ATTN_IMPLEMENTATION="${SEARCH_R1_ATTN_IMPLEMENTATION:-flash_attention_2}"
export SEARCH_R1_FORCE_MATH_SDP="${SEARCH_R1_FORCE_MATH_SDP:-0}"
export SEARCH_R1_DISABLE_TORCH_COMPILE="${SEARCH_R1_DISABLE_TORCH_COMPILE:-1}"
# HF+FSDP nested wrap breaks generate summon_full_params; keep wrap off by default.
export SEARCH_R1_HF_DISABLE_FSDP_WRAP="${SEARCH_R1_HF_DISABLE_FSDP_WRAP:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

MODEL_PATH="$(e04_resolve_model)"
IFS='|' read -r TRAIN_FILE VAL_FILE <<<"$(e04_resolve_data)"
n_gpus="$(e04_count_train_gpus)"
ENGINE="$(e04_resolve_rollout_engine)"

# --- paper-aligned (do not change lightly) ---
GROUP_SIZE="${E04_GROUP_SIZE:-5}"
MAX_TURNS="${PHASE0_MAX_TURNS:-4}"
LR="${E04_LR:-1e-6}"
WARMUP="${E04_LR_WARMUP:-0.285}"
KL_COEF="${E04_KL_COEF:-0.001}"
TOP_P="${E04_TOP_P:-1.0}"
TEMPERATURE="${E04_TEMPERATURE:-1.0}"
CLIP_RATIO="${E04_CLIP_RATIO:-0.2}"

# --- engineering batch/seq (original v0.2-scale defaults; need ~free GPUs) ---
TRAIN_BS="${E04_TRAIN_BS:-64}"
VAL_BS="${E04_VAL_BS:-64}"
MINI_BS="${E04_MINI_BS:-32}"
MICRO_BS="${E04_MICRO_BS:-4}"
LOGPROB_BS="${E04_LOGPROB_BS:-8}"
STEPS="${E04_STEPS:-500}"
SAVE_FREQ="${E04_SAVE_FREQ:-5}"
TEST_FREQ="${E04_TEST_FREQ:-50}"
VLLM_MEM="${E04_VLLM_GPU_MEM:-0.5}"
MAX_PROMPT_LEN="${E04_MAX_PROMPT_LEN:-4096}"
MAX_START_LEN="${E04_MAX_START_LEN:-2048}"
MAX_RESP_LEN="${E04_MAX_RESP_LEN:-500}"
MAX_OBS_LEN="${E04_MAX_OBS_LEN:-500}"
# FSDP offload: optimizer-only is much faster than param+grad+optim all-on.
PARAM_OFFLOAD="${E04_PARAM_OFFLOAD:-false}"
GRAD_OFFLOAD="${E04_GRAD_OFFLOAD:-false}"
OPTIMIZER_OFFLOAD="${E04_OPTIMIZER_OFFLOAD:-true}"
REMOVE_PADDING="${E04_REMOVE_PADDING:-True}"
# Optional subset for faster iteration (null = full official train set)
TRAIN_NUM="${E04_TRAIN_NUM:-null}"
VAL_NUM="${E04_VAL_NUM:-null}"

if [[ "${MICRO_BS}" -lt "${n_gpus}" ]]; then
  echo "[e04] bump MICRO_BS ${MICRO_BS} -> ${n_gpus} (Search-R1 //= n_gpus)"
  MICRO_BS="${n_gpus}"
fi
if [[ "${LOGPROB_BS}" -lt "${n_gpus}" ]]; then
  echo "[e04] bump LOGPROB_BS ${LOGPROB_BS} -> ${n_gpus}"
  LOGPROB_BS="${n_gpus}"
fi

EXP_NAME="${E04_EXP_NAME:-e04_grpo_qwen25_3b_instruct}"
OUT="${OUTPUT_DIR}/e04/${EXP_NAME}"
mkdir -p "${OUT}" "${LOG_DIR}"

# Persist resolved config for reproducibility
cat > "${OUT}/e04_run_config.env" <<EOF
MODEL_PATH=${MODEL_PATH}
TRAIN_FILE=${TRAIN_FILE}
VAL_FILE=${VAL_FILE}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}
n_gpus=${n_gpus}
GROUP_SIZE=${GROUP_SIZE}
MAX_TURNS=${MAX_TURNS}
LR=${LR}
WARMUP=${WARMUP}
KL_COEF=${KL_COEF}
TOP_P=${TOP_P}
TEMPERATURE=${TEMPERATURE}
CLIP_RATIO=${CLIP_RATIO}
TRAIN_BS=${TRAIN_BS}
VAL_BS=${VAL_BS}
MINI_BS=${MINI_BS}
MICRO_BS=${MICRO_BS}
STEPS=${STEPS}
RETRIEVER_URL=${RETRIEVER_URL}
ENGINE=${ENGINE}
NOTE=opt_attn_${SEARCH_R1_ATTN_IMPLEMENTATION}_offload_p${PARAM_OFFLOAD}_g${GRAD_OFFLOAD}_o${OPTIMIZER_OFFLOAD}_vllm${VLLM_MEM}_gpus_${CUDA_VISIBLE_DEVICES}
PARAM_OFFLOAD=${PARAM_OFFLOAD}
GRAD_OFFLOAD=${GRAD_OFFLOAD}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD}
REMOVE_PADDING=${REMOVE_PADDING}
VLLM_MEM=${VLLM_MEM}
LOGPROB_BS=${LOGPROB_BS}
ATTN=${SEARCH_R1_ATTN_IMPLEMENTATION}
EOF

echo "[e04] === Search-R1 GRPO (E04) ==="
echo "[e04] model=${MODEL_PATH}"
echo "[e04] train=${TRAIN_FILE}"
echo "[e04] val=${VAL_FILE}"
echo "[e04] gpus=${CUDA_VISIBLE_DEVICES} n=${n_gpus} rollout=${ENGINE}"
echo "[e04] G=${GROUP_SIZE} steps=${STEPS} train_bs=${TRAIN_BS} mini=${MINI_BS} micro=${MICRO_BS} logprob=${LOGPROB_BS}"
echo "[e04] seq prompt=${MAX_PROMPT_LEN} start=${MAX_START_LEN} resp=${MAX_RESP_LEN} obs=${MAX_OBS_LEN}"
echo "[e04] attn=${SEARCH_R1_ATTN_IMPLEMENTATION} remove_padding=${REMOVE_PADDING} vllm_mem=${VLLM_MEM}"
echo "[e04] offload param=${PARAM_OFFLOAD} grad=${GRAD_OFFLOAD} optim=${OPTIMIZER_OFFLOAD}"
echo "[e04] hf_disable_fsdp_wrap=${SEARCH_R1_HF_DISABLE_FSDP_WRAP} top_p=${TOP_P} temp=${TEMPERATURE} kl=${KL_COEF} state_masking=true"
echo "[e04] out=${OUT}"
echo "[e04] verl=$(python -c 'import verl; print(verl.__file__)')"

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
  actor_rollout_ref.model.use_remove_padding="${REMOVE_PADDING}" \
  actor_rollout_ref.actor.optim.lr="${LR}" \
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio="${WARMUP}" \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef="${KL_COEF}" \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.clip_ratio="${CLIP_RATIO}" \
  actor_rollout_ref.actor.state_masking=true \
  actor_rollout_ref.actor.ppo_mini_batch_size="${MINI_BS}" \
  actor_rollout_ref.actor.ppo_micro_batch_size="${MICRO_BS}" \
  actor_rollout_ref.actor.fsdp_config.param_offload="${PARAM_OFFLOAD}" \
  actor_rollout_ref.actor.fsdp_config.grad_offload="${GRAD_OFFLOAD}" \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload="${OPTIMIZER_OFFLOAD}" \
  actor_rollout_ref.rollout.log_prob_micro_batch_size="${LOGPROB_BS}" \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.name="${ENGINE}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_MEM}" \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.n_agent="${GROUP_SIZE}" \
  actor_rollout_ref.rollout.temperature="${TEMPERATURE}" \
  actor_rollout_ref.rollout.top_p="${TOP_P}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size="${LOGPROB_BS}" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  trainer.logger="['console','wandb']" \
  +trainer.val_only=false \
  +trainer.val_before_train="${E04_VAL_BEFORE_TRAIN:-false}" \
  trainer.default_hdfs_dir=null \
  trainer.n_gpus_per_node="${n_gpus}" \
  trainer.nnodes=1 \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.project_name=searchagent_rl_e04 \
  trainer.experiment_name="${EXP_NAME}" \
  trainer.total_epochs=15 \
  trainer.total_training_steps="${STEPS}" \
  trainer.default_local_dir="${OUT}" \
  max_turns="${MAX_TURNS}" \
  retriever.url="${RETRIEVER_URL}" \
  retriever.topk="${RETRIEVER_TOPK}" \
  2>&1 | tee "${LOG_DIR}/${EXP_NAME}.log"

echo "[e04] done -> ${OUT}"
echo "[e04] next: bash scripts/07_eval_e04.sh ${OUT}"
