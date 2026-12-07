#!/usr/bin/env bash
set -euo pipefail

KEY="${SEARCHR1_KEY:-$HOME/.ssh/searchr1_cpu}"
CHUNK_DIR="${CHUNK_DIR:-/data5/hejx/SearchAgent_RL/logs/xfer_chunks}"
REMOTE="ubuntu@211.159.225.178"
CONCURRENCY="${CONCURRENCY:-8}"

xfer() {
  local src="$1"
  local dest="$2"
  local i
  for i in 1 2 3 4 5 6 7 8; do
    if rsync -a --partial --inplace --timeout=180 \
      -e "ssh -i ${KEY} -o IdentitiesOnly=yes -o ServerAliveInterval=30 -o Compression=no -o TCPKeepAlive=yes" \
      "${src}" "${REMOTE}:${dest}"; then
      echo "[$(date -Is)] OK $(basename "${src}")"
      return 0
    fi
    echo "[$(date -Is)] RETRY ${i} $(basename "${src}")" >&2
    sleep 3
  done
  echo "[$(date -Is)] FAIL $(basename "${src}")" >&2
  return 1
}

echo "[$(date -Is)] begin parallel transfer concurrency=${CONCURRENCY}"

# Build job list: src|dest
JOBS_FILE="$(mktemp)"
trap 'rm -f "${JOBS_FILE}"' EXIT

echo "${CHUNK_DIR}/e5_model_essential.tar|/data/search-r1/models/e5_model_essential.tar" >>"${JOBS_FILE}"
for f in "${CHUNK_DIR}"/corpus_parts/*; do
  echo "${f}|/data/search-r1/data/chunks/corpus/$(basename "${f}")" >>"${JOBS_FILE}"
done
for f in "${CHUNK_DIR}"/index_parts/*; do
  echo "${f}|/data/search-r1/data/chunks/index/$(basename "${f}")" >>"${JOBS_FILE}"
done

echo "[$(date -Is)] jobs=$(wc -l <"${JOBS_FILE}")"

cat "${JOBS_FILE}" | xargs -P "${CONCURRENCY}" -I{} bash -c '
  KEY="'"${KEY}"'"
  REMOTE="'"${REMOTE}"'"
  item="$1"
  src="${item%%|*}"
  dest="${item#*|}"
  for i in 1 2 3 4 5 6 7 8; do
    if rsync -a --partial --inplace --timeout=180 \
      -e "ssh -i ${KEY} -o IdentitiesOnly=yes -o ServerAliveInterval=30 -o Compression=no -o TCPKeepAlive=yes" \
      "${src}" "${REMOTE}:${dest}"; then
      echo "[$(date -Is)] OK $(basename "${src}")"
      exit 0
    fi
    echo "[$(date -Is)] RETRY ${i} $(basename "${src}")" >&2
    sleep 3
  done
  echo "[$(date -Is)] FAIL $(basename "${src}")" >&2
  exit 1
' _ {}

echo "[$(date -Is)] ALL CHUNKS TRANSFERRED"
