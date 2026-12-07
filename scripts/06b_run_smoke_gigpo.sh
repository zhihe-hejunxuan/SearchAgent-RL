#!/usr/bin/env bash
# Phase 0 optional smoke: Similarity-based GiGPO (same budget as GRPO smoke).
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${TRAIN_ENV_NAME}"

export CUDA_VISIBLE_DEVICES="${TRAIN_CUDA_VISIBLE_DEVICES:-0,1,2}"
export WANDB_MODE="${WANDB_MODE:-offline}"

ENGINE="${1:-vllm}"
TRAIN_DATA="${PROCESSED_DATA_DIR}/phase0/train_tiny.parquet"
VAL_DATA="${PROCESSED_DATA_DIR}/phase0/test_tiny.parquet"
[[ -f "${TRAIN_DATA}" ]] || TRAIN_DATA="${PROCESSED_DATA_DIR}/phase0/train.parquet"
[[ -f "${VAL_DATA}" ]] || VAL_DATA="${PROCESSED_DATA_DIR}/phase0/test.parquet"

MODEL_PATH="${BASE_MODEL_PATH}"
[[ -f "${MODEL_PATH}/config.json" ]] || MODEL_PATH="${BASE_MODEL_NAME}"

train_data_size="${SMOKE_TRAIN_BS:-16}"
val_data_size="${SMOKE_VAL_BS:-16}"
group_size="${PHASE0_GROUP_SIZE}"
n_gpus=$(awk -F',' '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}")
mode="mean_std_norm"
enable_similarity=True
similarity_thresh=0.9

EXP_NAME="phase0_smoke_gigpo_sim0.9_qwen25_3b_lora"
OUT="${OUTPUT_DIR}/phase0/${EXP_NAME}"
mkdir -p "${OUT}" "${LOG_DIR}"

cd "${VERL_AGENT_ROOT}"
python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=gigpo \
    data.train_files="${TRAIN_DATA}" \
    data.val_files="${VAL_DATA}" \
    data.train_batch_size="${train_data_size}" \
    data.val_batch_size="${val_data_size}" \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=64 \
    actor_rollout_ref.actor.optim.lr=3e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.05 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=16 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name="${ENGINE}" \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.01 \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=0.95 \
    algorithm.gigpo.step_advantage_w=1.0 \
    algorithm.gigpo.mode="${mode}" \
    algorithm.gigpo.enable_similarity="${enable_similarity}" \
    algorithm.gigpo.similarity_thresh="${similarity_thresh}" \
    env.env_name=search \
    env.seed="${PHASE0_SEED}" \
    env.max_steps="${PHASE0_MAX_TURNS}" \
    env.rollout.n="${group_size}" \
    env.history_length=4 \
    env.search.search_url="${RETRIEVER_URL}" \
    trainer.critic_warmup=0 \
    trainer.logger="['console']" \
    trainer.project_name='searchagent_rl_phase0' \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.n_gpus_per_node="${n_gpus}" \
    trainer.nnodes=1 \
    trainer.save_freq=5 \
    trainer.test_freq=5 \
    trainer.total_epochs=1 \
    trainer.total_training_steps=5 \
    trainer.val_before_train=False \
    trainer.default_local_dir="${OUT}" \
    2>&1 | tee "${LOG_DIR}/${EXP_NAME}.log"

echo "[smoke-gigpo] finished. ckpt/log -> ${OUT} / ${LOG_DIR}/${EXP_NAME}.log"
