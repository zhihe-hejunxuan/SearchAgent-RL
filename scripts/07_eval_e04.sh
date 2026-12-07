#!/usr/bin/env bash
# E04 evaluation — same Search-R1 harness as training/E03 protocol.
#
# Mode A (default): official Search-R1 val_only on a HF model or actor ckpt path.
# Mode B: local concurrent E03 harness (src/eval/run_e03.py) for apples-to-apples
#         comparison with Phase0 E03 metrics / jsonl trajectories.
#
# Usage:
#   bash scripts/07_eval_e04.sh                         # eval base instruct (sanity)
#   bash scripts/07_eval_e04.sh /path/to/e04/exp        # prefer actor ckpt under exp
#   E04_EVAL_MODE=harness bash scripts/07_eval_e04.sh /path/to/hf_or_merged_model
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
source "${PROJECT_ROOT}/scripts/lib_e04_common.sh"

e04_activate_train_env
e04_require_retriever
e04_prepare_pythonpath

export CUDA_VISIBLE_DEVICES="${E04_EVAL_CUDA_VISIBLE_DEVICES:-${E04_TRAIN_CUDA_VISIBLE_DEVICES:-0,1}}"

MODE="${E04_EVAL_MODE:-val_only}"  # val_only | harness
CKPT_OR_EXP="${1:-}"
MODEL_PATH="$(e04_resolve_model)"

if [[ -n "${CKPT_OR_EXP}" ]]; then
  if [[ -f "${CKPT_OR_EXP}/config.json" ]]; then
    MODEL_PATH="${CKPT_OR_EXP}"
  elif [[ -f "${CKPT_OR_EXP}/actor/config.json" ]]; then
    MODEL_PATH="${CKPT_OR_EXP}/actor"
  elif [[ -d "${CKPT_OR_EXP}" ]]; then
    # Prefer latest actor global_step_* if present
    latest=$(find "${CKPT_OR_EXP}" -type d -name 'global_step_*' 2>/dev/null | sort -V | tail -1 || true)
    if [[ -n "${latest}" && -d "${latest}/actor" ]]; then
      MODEL_PATH="${latest}/actor"
    elif [[ -d "${CKPT_OR_EXP}/actor" ]]; then
      MODEL_PATH="${CKPT_OR_EXP}/actor"
    else
      MODEL_PATH="${CKPT_OR_EXP}"
    fi
  else
    echo "[e04-eval] path not found: ${CKPT_OR_EXP}"
    exit 1
  fi
fi

IFS='|' read -r TRAIN_FILE VAL_FILE <<<"$(e04_resolve_data)"
n_gpus="$(e04_count_train_gpus)"
ENGINE="$(e04_resolve_rollout_engine)"
VAL_BS="${E04_EVAL_VAL_BS:-64}"
VAL_NUM="${E04_EVAL_VAL_NUM:-null}"
MAX_TURNS="${PHASE0_MAX_TURNS:-4}"
EXP_NAME="${E04_EVAL_EXP_NAME:-e04_eval_$(date +%Y%m%d_%H%M%S)}"
OUT="${OUTPUT_DIR}/e04/${EXP_NAME}"
mkdir -p "${OUT}" "${LOG_DIR}"

echo "[e04-eval] mode=${MODE}"
echo "[e04-eval] model=${MODEL_PATH}"
echo "[e04-eval] val=${VAL_FILE}"
echo "[e04-eval] gpus=${CUDA_VISIBLE_DEVICES} n=${n_gpus} rollout=${ENGINE}"
echo "[e04-eval] out=${OUT}"

if [[ "${MODE}" == "harness" ]]; then
  # Same concurrent harness used for E03 (HF weights / merged ckpt only).
  python -u "${PROJECT_ROOT}/src/eval/run_e03.py" \
    --model "${MODEL_PATH}" \
    --data "${VAL_FILE}" \
    --output-dir "${OUT}" \
    --max-samples "${PHASE0_EVAL_SAMPLES}" \
    --seed "${PHASE0_SEED}" \
    --search-url "${RETRIEVER_URL}" \
    --topk "${RETRIEVER_TOPK}" \
    --max-turns "${MAX_TURNS}" \
    --max-response-length 500 \
    --max-obs-length 500 \
    --batch-size "${PHASE0_BATCH_SIZE}" \
    --search-workers "${PHASE0_SEARCH_WORKERS}" \
    --max-retries "${PHASE0_MAX_RETRIES}" \
    2>&1 | tee "${LOG_DIR}/${EXP_NAME}.log"
  # Rename summary for clarity
  if [[ -f "${OUT}/e03_summary.json" ]]; then
    python - <<PY
import json
from pathlib import Path
out = Path("${OUT}")
s = json.loads((out / "e03_summary.json").read_text())
s["method"] = "E04_Search-R1_GRPO_eval_harness"
s["model"] = "${MODEL_PATH}"
(out / "e04_summary.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))
print("[e04-eval] wrote", out / "e04_summary.json")
PY
  fi
  echo "[e04-eval] harness done -> ${OUT}"
  exit 0
fi

# Official Search-R1 val_only (GRPO-compatible settings; n_agent=1 for eval)
cd "${SEARCH_R1_ROOT}"
python -u -m verl.trainer.main_ppo \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.train_data_num=null \
  data.val_data_num="${VAL_NUM}" \
  data.train_batch_size=8 \
  data.val_batch_size="${VAL_BS}" \
  data.max_prompt_length=4096 \
  data.max_response_length=500 \
  data.max_start_length=2048 \
  data.max_obs_length=500 \
  data.shuffle_train_dataloader=False \
  algorithm.adv_estimator=grpo \
  algorithm.no_think_rl=false \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=true \
  actor_rollout_ref.model.use_remove_padding=False \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.use_kl_loss=true \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.state_masking=true \
  actor_rollout_ref.actor.ppo_mini_batch_size=8 \
  actor_rollout_ref.actor.ppo_micro_batch_size=2 \
  actor_rollout_ref.actor.fsdp_config.param_offload=true \
  actor_rollout_ref.actor.fsdp_config.grad_offload=true \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true \
  actor_rollout_ref.rollout.log_prob_micro_batch_size=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.name="${ENGINE}" \
  actor_rollout_ref.rollout.gpu_memory_utilization="${E04_VLLM_GPU_MEM:-0.5}" \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.n_agent=1 \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.ref.log_prob_micro_batch_size=8 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  trainer.logger="['console']" \
  +trainer.val_only=true \
  +trainer.val_before_train=true \
  trainer.default_hdfs_dir=null \
  trainer.n_gpus_per_node="${n_gpus}" \
  trainer.nnodes=1 \
  trainer.project_name=searchagent_rl_e04 \
  trainer.experiment_name="${EXP_NAME}" \
  trainer.total_training_steps=1 \
  trainer.default_local_dir="${OUT}" \
  max_turns="${MAX_TURNS}" \
  retriever.url="${RETRIEVER_URL}" \
  retriever.topk="${RETRIEVER_TOPK}" \
  2>&1 | tee "${LOG_DIR}/${EXP_NAME}.log"

echo "[e04-eval] val_only done -> ${OUT} / ${LOG_DIR}/${EXP_NAME}.log"
