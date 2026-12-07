#!/usr/bin/env bash
# Download model, Search-R1 train data, wiki18 corpus + e5 index.
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"

# Prefer retriever env for HF downloads (lighter); fall back to train env / base.
if conda env list | awk '{print $1}' | grep -qx "${RETRIEVER_ENV_NAME}"; then
  conda activate "${RETRIEVER_ENV_NAME}"
elif conda env list | awk '{print $1}' | grep -qx "${TRAIN_ENV_NAME}"; then
  conda activate "${TRAIN_ENV_NAME}"
else
  conda activate base
fi
pip install -q "huggingface_hub>=0.23" datasets

# Prefer HF mirror when huggingface.co is unreachable (common in CN clusters).
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
echo "[download] HF_ENDPOINT=${HF_ENDPOINT}"

hf_download() {
  # Compatible across huggingface_hub CLI entrypoints.
  if command -v hf >/dev/null 2>&1; then
    hf download "$@"
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli download "$@"
  else
    python -m huggingface_hub.commands.huggingface_cli download "$@"
  fi
}

mkdir -p "${MODEL_DIR}" "${RETRIEVAL_DIR}" "${RAW_DATA_DIR}" "${LOG_DIR}"
LOG="${LOG_DIR}/download_assets_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG}") 2>&1

echo "[download] HF_HOME=${HF_HOME}"

download_model() {
  if [[ -f "${BASE_MODEL_PATH}/config.json" ]]; then
    echo "[skip] model already exists: ${BASE_MODEL_PATH}"
    return
  fi
  echo "[download] model ${BASE_MODEL_NAME} -> ${BASE_MODEL_PATH}"
  hf_download "${BASE_MODEL_NAME}" --local-dir "${BASE_MODEL_PATH}"
}

download_retrieval() {
  if [[ -f "${RETRIEVAL_DIR}/e5_Flat.index" && -f "${RETRIEVAL_DIR}/wiki-18.jsonl" ]]; then
    echo "[skip] retrieval assets already exist"
    return
  fi
  echo "[download] wiki18 e5 index + corpus -> ${RETRIEVAL_DIR}"
  python "${VERL_AGENT_ROOT}/examples/search/searchr1_download.py" --local_dir "${RETRIEVAL_DIR}"
  if [[ ! -f "${RETRIEVAL_DIR}/e5_Flat.index" ]]; then
    echo "[merge] concatenating index parts"
    cat "${RETRIEVAL_DIR}"/part_* > "${RETRIEVAL_DIR}/e5_Flat.index"
  fi
  if [[ -f "${RETRIEVAL_DIR}/wiki-18.jsonl.gz" && ! -f "${RETRIEVAL_DIR}/wiki-18.jsonl" ]]; then
    echo "[ungzip] wiki-18.jsonl.gz"
    gzip -dk "${RETRIEVAL_DIR}/wiki-18.jsonl.gz" || gzip -d "${RETRIEVAL_DIR}/wiki-18.jsonl.gz"
  fi
  # optional: download e5 encoder into local cache
  hf_download "${RETRIEVER_MODEL}" --local-dir "${MODEL_DIR}/e5-base-v2" || true
}

download_qa_raw() {
  # Official Search-R1 processed nq+hotpotqa train set
  local out="${RAW_DATA_DIR}/nq_hotpotqa_train"
  if [[ -d "${out}" ]] && find "${out}" -type f | grep -q .; then
    echo "[skip] QA raw dataset already present: ${out}"
    return
  fi
  echo "[download] PeterJinGo/nq_hotpotqa_train -> ${out}"
  mkdir -p "${out}"
  hf_download PeterJinGo/nq_hotpotqa_train --repo-type dataset --local-dir "${out}"
}

download_model
download_retrieval
download_qa_raw

echo "[download] finished"
ls -lh "${BASE_MODEL_PATH}" 2>/dev/null | head || true
ls -lh "${RETRIEVAL_DIR}" | head
ls -lh "${RAW_DATA_DIR}/nq_hotpotqa_train" 2>/dev/null | head || true
