#!/usr/bin/env bash
# E05 checkpoint eval (checkpoint-parallel): each GPU evaluates one merged HF ckpt
# over the FULL 128-sample official Search-R1 test set (same protocol as E03/E04).
#
# Usage:
#   E05_EVAL_GPUS="1,2,4,5,6,7" \
#   E05_EVAL_STEPS="50,100,125,150,175,200" \
#   bash scripts/08_eval_e05.sh
#
# Every step in E05_EVAL_STEPS must already be merged under
#   ${OUTPUT_DIR}/e05/merged_hf/global_step_<N>  (see scripts/merge_e05_ckpt.py).
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${E04_TRAIN_ENV_NAME:-${TRAIN_ENV_NAME}}"

EVAL_FILE="${E04_EVAL_FILE:-${RAW_DATA_DIR}/nq_hotpotqa_train/test.parquet}"
MAX_SAMPLES="${PHASE0_EVAL_SAMPLES:-128}"
SEED="${PHASE0_SEED:-42}"
MAX_TURNS="${PHASE0_MAX_TURNS:-4}"
BATCH_SIZE="${PHASE0_BATCH_SIZE:-8}"

GPUS_CSV="${E05_EVAL_GPUS:-1,2,4,5,6,7}"
STEPS_CSV="${E05_EVAL_STEPS:-50,100,125,150,175,200}"
IFS=',' read -r -a GPUS <<< "${GPUS_CSV}"
IFS=',' read -r -a STEPS <<< "${STEPS_CSV}"

[[ "${#GPUS[@]}" -eq "${#STEPS[@]}" ]] || {
  echo "[eval-e05] GPUS and STEPS must have same length (${#GPUS[@]} vs ${#STEPS[@]})"; exit 1; }

if ! curl -sf -m 5 "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/docs" >/dev/null; then
  echo "[eval-e05] retriever not ready; start: bash scripts/04_start_retriever.sh"; exit 1
fi

ROOT="${OUTPUT_DIR}/e05/e05_eval"
mkdir -p "${ROOT}" "${LOG_DIR}"
echo "[eval-e05] data=${EVAL_FILE} n=${MAX_SAMPLES} seed=${SEED} max_turns=${MAX_TURNS}"
echo "[eval-e05] gpus=${GPUS_CSV} steps=${STEPS_CSV}"

PIDS=()
for i in "${!STEPS[@]}"; do
  step="${STEPS[$i]}"
  gpu="${GPUS[$i]}"
  ckpt="${OUTPUT_DIR}/e05/merged_hf/global_step_${step}"
  [[ -f "${ckpt}/model.safetensors" ]] || { echo "[eval-e05] missing ${ckpt}"; exit 1; }
  out="${ROOT}/global_step_${step}"
  mkdir -p "${out}"
  log="${out}/eval.log"
  echo "[eval-e05] GPU ${gpu} <- global_step_${step}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
  TOKENIZERS_PARALLELISM=false \
  PYTHONUNBUFFERED=1 \
  nohup python -u "${PROJECT_ROOT}/src/eval/run_e03.py" \
    --model "${ckpt}" \
    --data "${EVAL_FILE}" \
    --output-dir "${out}" \
    --max-samples "${MAX_SAMPLES}" \
    --seed "${SEED}" \
    --search-url "${RETRIEVER_URL}" \
    --topk "${RETRIEVER_TOPK}" \
    --max-turns "${MAX_TURNS}" \
    --max-response-length 500 \
    --max-obs-length 500 \
    --batch-size "${BATCH_SIZE}" \
    --search-workers "${PHASE0_SEARCH_WORKERS:-8}" \
    --max-retries "${PHASE0_MAX_RETRIES:-3}" \
    --shard-id 0 \
    --num-shards 1 \
    > "${log}" 2>&1 &
  PIDS+=("$!")
done

echo "[eval-e05] pids=${PIDS[*]}"
fail=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    echo "[eval-e05] global_step_${STEPS[$i]} FAILED (pid=${PIDS[$i]}); see ${ROOT}/global_step_${STEPS[$i]}/eval.log"
    fail=1
  else
    echo "[eval-e05] global_step_${STEPS[$i]} done"
  fi
done
[[ "${fail}" -eq 0 ]] || exit 1

echo "[eval-e05] === summary ==="
python -u - <<PY
import json
from pathlib import Path

root = Path("${ROOT}")
rows = []
for step in [int(x) for x in "${STEPS_CSV}".split(",")]:
    p = root / f"global_step_{step}" / "e03_summary.json"
    if not p.exists():
        print(f"  step {step}: MISSING")
        continue
    s = json.loads(p.read_text())
    em = s["qa"]["em"] * 100
    f1 = s["qa"]["f1"] * 100
    agent = s["agent"]
    rows.append((step, em, f1, agent["avg_search_turns"], agent["valid_action_rate"]))
    print(f"  step {step:>3}: EM={em:5.2f}%  F1={f1:5.2f}%  "
          f"avg_search={agent['avg_search_turns']:.2f}  valid={agent['valid_action_rate']:.3f}")

# write a combined csv for easy diffing
with (root / "e05_eval_summary.csv").open("w") as f:
    f.write("global_step,em,f1,avg_search_turns,valid_action_rate\n")
    for step, em, f1, st, va in rows:
        f.write(f"{step},{em:.4f},{f1:.4f},{st:.4f},{va:.4f}\n")
print(f"[eval-e05] wrote {root}/e05_eval_summary.csv")
PY
