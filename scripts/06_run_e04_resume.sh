#!/usr/bin/env bash
# E04 resume: continue the r55 GRPO run from global step 100 (= r55 local step 45).
# Original r55 run OOM'd at local step ~50 due to shared-cluster memory pressure on
# GPU 2 (which also hosted the retriever). This resume keeps the retriever on 2,4 and
# moves training to 1,3,5,6,7 so they no longer overlap.
#
# Params are pinned to the original r55 config (see
# outputs/e04/e04_grpo_qwen25_3b_vllm_5gpu_r55/e04_run_config.env); only the model
# path, GPUs, remaining-step budget and output dir change.
#
# Usage:
#   E04_RESUME_GPUS=1,3,5,6,7 E04_RESUME_STEPS=400 nohup bash scripts/06_run_e04_resume.sh > logs/e04_r55_resume_nohup.out 2>&1 &
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
source "${PROJECT_ROOT}/scripts/lib_e04_common.sh"

e04_activate_train_env
e04_require_retriever
e04_prepare_pythonpath

# --- GPU / resume knobs (override via env) ---
export E04_TRAIN_CUDA_VISIBLE_DEVICES="${E04_RESUME_GPUS:-1,3,5,6,7}"
export CUDA_VISIBLE_DEVICES="${E04_TRAIN_CUDA_VISIBLE_DEVICES}"
export SEARCH_R1_ATTN_IMPLEMENTATION="${SEARCH_R1_ATTN_IMPLEMENTATION:-flash_attention_2}"
export SEARCH_R1_FORCE_MATH_SDP="${SEARCH_R1_FORCE_MATH_SDP:-0}"
export SEARCH_R1_DISABLE_TORCH_COMPILE="${SEARCH_R1_DISABLE_TORCH_COMPILE:-1}"
export SEARCH_R1_HF_DISABLE_FSDP_WRAP="${SEARCH_R1_HF_DISABLE_FSDP_WRAP:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

n_gpus="$(e04_count_train_gpus)"

# --- pinned to original r55 config (resume knobs overridable via env) ---
MODEL_PATH="${E04_RESUME_MODEL_PATH:-${PROJECT_ROOT}/outputs/e04/e04_grpo_qwen25_3b_vllm_5gpu_r55/actor/global_step_45}"
TRAIN_FILE="${RAW_DATA_DIR}/nq_hotpotqa_train/train.parquet"
VAL_FILE="${RAW_DATA_DIR}/nq_hotpotqa_train/test.parquet"
GROUP_SIZE=5
MAX_TURNS=4
LR=1e-6
WARMUP=0.285
KL_COEF=0.001
TOP_P=1.0
TEMPERATURE=1.0
CLIP_RATIO=0.2
TRAIN_BS=60
VAL_BS=60
MINI_BS="${E04_RESUME_MINI_BS:-30}"
MICRO_BS="${E04_RESUME_MICRO_BS:-15}"
LOGPROB_BS="${E04_RESUME_LOGPROB_BS:-40}"
STEPS="${E04_RESUME_STEPS:-400}"
SAVE_FREQ=5
TEST_FREQ=50
VLLM_MEM="${E04_RESUME_VLLM_MEM:-0.42}"
MAX_PROMPT_LEN=4096
MAX_START_LEN=2048
MAX_RESP_LEN=500
MAX_OBS_LEN=500
PARAM_OFFLOAD=false
GRAD_OFFLOAD=false
OPTIMIZER_OFFLOAD=true
REMOVE_PADDING=True

[[ -f "${MODEL_PATH}/config.json" ]] || { echo "[e04-resume] missing ckpt ${MODEL_PATH}"; exit 1; }

EXP_NAME="${E04_RESUME_EXP_NAME:-e04_grpo_qwen25_3b_vllm_5gpu_r55_resume}"
OUT="${OUTPUT_DIR}/e04/${EXP_NAME}"
mkdir -p "${OUT}" "${LOG_DIR}"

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
ENGINE=vllm
PARAM_OFFLOAD=${PARAM_OFFLOAD}
GRAD_OFFLOAD=${GRAD_OFFLOAD}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD}
REMOVE_PADDING=${REMOVE_PADDING}
VLLM_MEM=${VLLM_MEM}
LOGPROB_BS=${LOGPROB_BS}
ATTN=${SEARCH_R1_ATTN_IMPLEMENTATION}
EOF

echo "[e04-resume] === E04 r55 resume (from global step 100) ==="
echo "[e04-resume] model=${MODEL_PATH}"
echo "[e04-resume] gpus=${CUDA_VISIBLE_DEVICES} n=${n_gpus} steps=${STEPS}"
echo "[e04-resume] out=${OUT}"

cd "${SEARCH_R1_ROOT}"
python -u -m verl.trainer.main_ppo \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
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
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.gpu_memory_utilization="${VLLM_MEM}" \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.n_agent="${GROUP_SIZE}" \
  actor_rollout_ref.rollout.temperature="${TEMPERATURE}" \
  actor_rollout_ref.rollout.top_p="${TOP_P}" \
  actor_rollout_ref.ref.log_prob_micro_batch_size="${LOGPROB_BS}" \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  trainer.logger="['console','wandb']" \
  +trainer.val_only=false \
  +trainer.val_before_train=false \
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

echo "[e04-resume] done -> ${OUT}"
