#!/usr/bin/env bash
# Multi-GPU data-parallel E04 harness eval (same protocol as E03).
# Each listed GPU loads a full model replica and evaluates a contiguous shard of
# the seeded N-sample set → Overall EM matches single-GPU (order-invariant mean).
#
# Usage:
#   bash scripts/07_eval_e04_multigpu.sh /path/to/actor/global_step_XX
#   E04_EVAL_GPUS=2,4,5,6,7 bash scripts/07_eval_e04_multigpu.sh /path/to/ckpt
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${E04_TRAIN_ENV_NAME:-${TRAIN_ENV_NAME}}"

CKPT="${1:-}"
[[ -n "${CKPT}" ]] || { echo "usage: $0 /path/to/hf_ckpt"; exit 1; }
[[ -f "${CKPT}/config.json" ]] || { echo "[eval-mgpu] missing config.json: ${CKPT}"; exit 1; }

if ! curl -sf -m 5 "http://${RETRIEVER_HOST}:${RETRIEVER_PORT}/docs" >/dev/null; then
  echo "[eval-mgpu] retriever not ready; start: bash scripts/04_start_retriever.sh"
  exit 1
fi

GPUS_CSV="${E04_EVAL_GPUS:-2,4,5,6,7}"
IFS=',' read -r -a GPUS <<< "${GPUS_CSV}"
NUM_SHARDS="${#GPUS[@]}"
[[ "${NUM_SHARDS}" -ge 1 ]] || { echo "[eval-mgpu] empty E04_EVAL_GPUS"; exit 1; }

EVAL_FILE="${E04_EVAL_FILE:-${RAW_DATA_DIR}/nq_hotpotqa_train/test.parquet}"
MAX_SAMPLES="${PHASE0_EVAL_SAMPLES:-128}"
SEED="${PHASE0_SEED:-42}"
BATCH_SIZE="${PHASE0_BATCH_SIZE:-8}"
MAX_TURNS="${PHASE0_MAX_TURNS:-4}"
EXP_NAME="${E04_EVAL_EXP_NAME:-e04_eval_mgpu_$(date +%Y%m%d_%H%M%S)}"
OUT="${OUTPUT_DIR}/e04/${EXP_NAME}"
mkdir -p "${OUT}" "${LOG_DIR}"

echo "[eval-mgpu] model=${CKPT}"
echo "[eval-mgpu] data=${EVAL_FILE} n=${MAX_SAMPLES} seed=${SEED}"
echo "[eval-mgpu] gpus=${GPUS_CSV} shards=${NUM_SHARDS}"
echo "[eval-mgpu] out=${OUT}"

PIDS=()
for i in "${!GPUS[@]}"; do
  gpu="${GPUS[$i]}"
  shard_dir="${OUT}/shard_${i}"
  mkdir -p "${shard_dir}"
  log="${OUT}/shard_${i}.log"
  echo "[eval-mgpu] launch shard ${i}/${NUM_SHARDS} on GPU ${gpu}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
  TOKENIZERS_PARALLELISM=false \
  PYTHONUNBUFFERED=1 \
  nohup python -u "${PROJECT_ROOT}/src/eval/run_e03.py" \
    --model "${CKPT}" \
    --data "${EVAL_FILE}" \
    --output-dir "${shard_dir}" \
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
    --shard-id "${i}" \
    --num-shards "${NUM_SHARDS}" \
    > "${log}" 2>&1 &
  PIDS+=("$!")
done

echo "[eval-mgpu] pids=${PIDS[*]}"
fail=0
for i in "${!PIDS[@]}"; do
  if ! wait "${PIDS[$i]}"; then
    echo "[eval-mgpu] shard ${i} FAILED (pid=${PIDS[$i]}); see ${OUT}/shard_${i}.log"
    fail=1
  else
    echo "[eval-mgpu] shard ${i} done"
  fi
done
[[ "${fail}" -eq 0 ]] || exit 1

python -u - <<PY
import json, time
from pathlib import Path

out = Path("${OUT}")
model = "${CKPT}"
records = []
for i in range(${NUM_SHARDS}):
    p = out / f"shard_{i}" / "e03_records.jsonl"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

n = len(records)
if n == 0:
    raise SystemExit("no records")

def mean(key):
    return sum(r[key] for r in records) / n

summary = {
    "method": "E04_Search-R1_GRPO_eval_harness_multigpu",
    "model": model,
    "n": n,
    "seconds": None,
    "qa": {"em": mean("em"), "f1": mean("f1")},
    "agent": {
        "search_usage_rate": sum(1 for r in records if r.get("search_turns", 0) > 0) / n,
        "avg_search_turns": mean("search_turns"),
        "valid_action_rate": mean("valid_action_rate"),
        "answer_completion_rate": sum(1 for r in records if r.get("answered")) / n,
        "avg_generated_tokens": mean("generated_tokens"),
    },
    "config": {
        "max_turns": ${MAX_TURNS},
        "batch_size": ${BATCH_SIZE},
        "max_samples": ${MAX_SAMPLES},
        "seed": ${SEED},
        "greedy": True,
        "gpus": "${GPUS_CSV}",
        "num_shards": ${NUM_SHARDS},
        "prompt": "official_search_r1_from_parquet",
        "compare_with": "E01-E03 Overall EM (N=128, seed=42, greedy)",
    },
    "global_step_note": "ckpt local_step_45 ~= global step 100 (40+15+45)",
}
(out / "e03_records.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
(out / "e04_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
(out / "e03_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(summary, indent=2, ensure_ascii=False))
print(f"[eval-mgpu] Overall EM={summary['qa']['em']*100:.2f}%  F1={summary['qa']['f1']*100:.2f}%  n={n}")
print(f"[eval-mgpu] wrote {out/'e04_summary.json'}")
PY

echo "[eval-mgpu] done -> ${OUT}"
