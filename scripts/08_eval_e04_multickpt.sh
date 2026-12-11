#!/usr/bin/env bash
# E04 multi-checkpoint eval (checkpoint-parallel): each GPU evaluates one E04 HF ckpt
# over the FULL 128-sample official Search-R1 test set (same protocol as E03/E04).
#
# E04 ckpts are already HF-format (Search-R1 veRL saves safetensors), so no merging
# is needed — run_e03.py loads them directly.
#
# Usage:
#   E04_EVAL_GPUS="0,1,4,5,6,7" bash scripts/08_eval_e04_multickpt.sh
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

GPUS_CSV="${E04_EVAL_GPUS:-0,1,4,5,6,7}"
IFS=',' read -r -a GPUS <<< "${GPUS_CSV}"

# "label|relative_ckpt_path" — global step = resume-chain cumulative step
CKPTS=(
  "g100|e04_grpo_qwen25_3b_vllm_5gpu_r55/actor/global_step_45"
  "g135|e04_grpo_qwen25_3b_vllm_5gpu_r55_resume/actor/global_step_35"
  "g180|e04_grpo_qwen25_3b_vllm_5gpu_r55_resume2/actor/global_step_45"
  "g200|e04_grpo_qwen25_3b_vllm_4gpu_r55_resume3/actor/global_step_20"
  "g225|e04_grpo_qwen25_3b_vllm_4gpu_r55_resume3/actor/global_step_45"
  "g245|e04_grpo_qwen25_3b_vllm_4gpu_r55_resume4/actor/global_step_20"
)

[[ "${#GPUS[@]}" -eq "${#CKPTS[@]}" ]] || {
  echo "[eval-e04] GPUS(${#GPUS[@]}) and CKPTS(${#CKPTS[@]}) length mismatch"; exit 1; }

if ! curl -sf -m 5 "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/docs" >/dev/null; then
  echo "[eval-e04] retriever not ready; start: bash scripts/04_start_retriever.sh"; exit 1
fi

ROOT="${OUTPUT_DIR}/e04/e04_eval_multickpt"
mkdir -p "${ROOT}" "${LOG_DIR}"
echo "[eval-e04] data=${EVAL_FILE} n=${MAX_SAMPLES} seed=${SEED} max_turns=${MAX_TURNS}"
echo "[eval-e04] gpus=${GPUS_CSV}"

PIDS=()
for i in "${!CKPTS[@]}"; do
  label="${CKPTS[$i]%%|*}"
  rel="${CKPTS[$i]##*|}"
  gpu="${GPUS[$i]}"
  ckpt="${OUTPUT_DIR}/e04/${rel}"
  [[ -f "${ckpt}/config.json" ]] || { echo "[eval-e04] missing ${ckpt}"; exit 1; }
  out="${ROOT}/${label}"
  mkdir -p "${out}"
  log="${out}/eval.log"
  echo "[eval-e04] GPU ${gpu} <- ${label} (${rel})"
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

echo "[eval-e04] pids=${PIDS[*]}"
fail=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    echo "[eval-e04] ${CKPTS[$i]%%|*} FAILED; see ${ROOT}/${CKPTS[$i]%%|*}/eval.log"
    fail=1
  else
    echo "[eval-e04] ${CKPTS[$i]%%|*} done"
  fi
done
[[ "${fail}" -eq 0 ]] || exit 1

echo "[eval-e04] === summary ==="
python -u - <<PY
import json
from pathlib import Path
root = Path("${ROOT}")
labels = [c.split('|')[0] for c in """${CKPTS[*]}""".split()]
rows = []
for lab in labels:
    p = root / lab / "e03_summary.json"
    if not p.exists():
        print(f"  {lab}: MISSING"); continue
    s = json.loads(p.read_text())
    em, f1 = s["qa"]["em"]*100, s["qa"]["f1"]*100
    a = s["agent"]
    rows.append((lab, em, f1, a["search_usage_rate"]*100, a["avg_search_turns"]))
    print(f"  {lab:>5}: EM={em:5.2f}%  F1={f1:5.2f}%  search={a['search_usage_rate']*100:.1f}%  turns={a['avg_search_turns']:.2f}")
with (root / "e04_multickpt_summary.csv").open("w") as f:
    f.write("ckpt,em,f1,search_usage_rate,avg_search_turns\n")
    for lab, em, f1, sr, st in rows:
        f.write(f"{lab},{em:.4f},{f1:.4f},{sr:.4f},{st:.4f}\n")
print(f"[eval-e04] wrote {root}/e04_multickpt_summary.csv")
PY
