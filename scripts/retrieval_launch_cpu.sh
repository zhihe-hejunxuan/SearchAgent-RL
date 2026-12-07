#!/usr/bin/env bash
set -euo pipefail

INDEX_PATH=/data/search-r1/data/e5_Flat.index
CORPUS_PATH=/data/search-r1/data/wiki-18.jsonl
MODEL_PATH=/data/search-r1/models/e5-base-v2

cd /opt/Search-R1

export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-12}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-12}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export RETRIEVAL_CPU_THREADS=${RETRIEVAL_CPU_THREADS:-12}
export RETRIEVAL_BATCH_SIZE=${RETRIEVAL_BATCH_SIZE:-64}
export TOKENIZERS_PARALLELISM=false
export HF_HOME=/data/search-r1/cache/huggingface
export HF_HUB_CACHE=/data/search-r1/cache/huggingface/hub

exec /opt/search-r1-venv/bin/python \
  search_r1/search/retrieval_server.py \
  --index_path "$INDEX_PATH" \
  --corpus_path "$CORPUS_PATH" \
  --topk 3 \
  --retriever_name e5 \
  --retriever_model "$MODEL_PATH"
