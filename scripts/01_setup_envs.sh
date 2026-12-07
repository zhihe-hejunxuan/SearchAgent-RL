#!/usr/bin/env bash
# Create conda envs: verl-agent (training) + retriever (search server).
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"

# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"

setup_train_env() {
  echo "[setup] Creating/updating train env: ${TRAIN_ENV_NAME}"
  if ! conda env list | awk '{print $1}' | grep -qx "${TRAIN_ENV_NAME}"; then
    conda create -y -n "${TRAIN_ENV_NAME}" python=3.12
  fi
  conda activate "${TRAIN_ENV_NAME}"

  pip install --upgrade pip
  # Match verl-agent README
  pip install "vllm==0.11.0"
  pip install "flash-attn==2.7.4.post1" --no-build-isolation --no-cache-dir || {
    echo "[warn] flash-attn install failed; continue and retry later if needed"
  }
  pip install -e "${VERL_AGENT_ROOT}"
  pip install -e "${VERL_AGENT_ROOT}/agent_system/environments/env_package/search/third_party"
  pip install "gym==0.26.2"
  pip install peft wandb tensorboard huggingface_hub datasets pandas pyarrow

  python - <<'PY'
import torch, vllm, transformers
print("torch", torch.__version__, "cuda", torch.version.cuda, "avail", torch.cuda.is_available())
print("vllm", vllm.__version__)
print("transformers", transformers.__version__)
PY
  conda deactivate
}

setup_retriever_env() {
  echo "[setup] Creating/updating retriever env: ${RETRIEVER_ENV_NAME}"
  if ! conda env list | awk '{print $1}' | grep -qx "${RETRIEVER_ENV_NAME}"; then
    conda create -y -n "${RETRIEVER_ENV_NAME}" python=3.10
  fi
  conda activate "${RETRIEVER_ENV_NAME}"

  conda install -y "numpy=1.26.4"
  pip install --upgrade pip
  pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124
  pip install transformers datasets pyserini huggingface_hub uvicorn fastapi
  # faiss-gpu via conda
  conda install -y -c pytorch -c nvidia faiss-gpu=1.8.0 || {
    echo "[warn] faiss-gpu conda install failed; trying faiss-cpu fallback"
    pip install faiss-cpu
  }

  python - <<'PY'
import torch, faiss
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("faiss", getattr(faiss, "__version__", "unknown"), "gpus", faiss.get_num_gpus())
PY
  conda deactivate
}

mkdir -p "${LOG_DIR}"
setup_train_env 2>&1 | tee "${LOG_DIR}/setup_train_env.log"
setup_retriever_env 2>&1 | tee "${LOG_DIR}/setup_retriever_env.log"
echo "[setup] Done. Logs under ${LOG_DIR}"
