#!/usr/bin/env bash
# Preprocess Search-R1 dataset into parquet used by verl-agent, plus Phase0 subsets.
# Prefer local files from scripts/02; only fall back to HF mirror if missing.
set -euo pipefail
source "$(cd "$(dirname "$0")/.." && pwd)/configs/env.sh"
# shellcheck disable=SC1091
source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate "${TRAIN_ENV_NAME}"

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

OUT_DIR="${PROCESSED_DATA_DIR}/searchR1_processed_direct"
PHASE0_DIR="${PROCESSED_DATA_DIR}/phase0"
LOCAL_RAW="${RAW_DATA_DIR}/nq_hotpotqa_train"
mkdir -p "${OUT_DIR}" "${PHASE0_DIR}" "${LOG_DIR}"

LOG="${LOG_DIR}/prepare_data_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG}") 2>&1

echo "[prepare] HF_ENDPOINT=${HF_ENDPOINT}"
echo "[prepare] local_raw=${LOCAL_RAW}"

cd "${VERL_AGENT_ROOT}"

python - <<PY
import json
import os
import sys
from pathlib import Path

import pandas as pd

# Reuse official row transform
sys.path.insert(0, "${VERL_AGENT_ROOT}")
os.chdir("${VERL_AGENT_ROOT}")

# Bind the module-level names expected by process_single_row
import examples.data_preprocess.preprocess_search_r1_dataset as prep

prep.system_content = prep.DEFAULT_SYSTEM_CONTENT
prep.user_content_prefix = prep.DEFAULT_USER_CONTENT_PREFIX

local_raw = Path("${LOCAL_RAW}")
out_dir = Path("${OUT_DIR}")
phase0 = Path("${PHASE0_DIR}")
out_dir.mkdir(parents=True, exist_ok=True)
phase0.mkdir(parents=True, exist_ok=True)

def process_split(split: str) -> pd.DataFrame:
    local_file = local_raw / f"{split}.parquet"
    if local_file.exists():
        print(f"[local] load {local_file}")
        df_raw = pd.read_parquet(local_file)
    else:
        print(f"[mirror] download {split}.parquet via HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}")
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            repo_id="PeterJinGo/nq_hotpotqa_train",
            filename=f"{split}.parquet",
            repo_type="dataset",
            local_dir=str(local_raw),
        )
        df_raw = pd.read_parquet(path)

    print(f"[{split}] raw rows={len(df_raw)}")
    df_processed = df_raw.apply(
        lambda row: prep.process_single_row(row, current_split_name=split, row_index=row.name),
        axis=1,
    )
    out = out_dir / f"{split}.parquet"
    df_processed.to_parquet(out, index=False)
    print(f"[save] {out} rows={len(df_processed)}")
    return df_processed

train = process_split("train")
test = process_split("test")

seed = int("${PHASE0_SEED}")
n_train = min(int("${PHASE0_TRAIN_SAMPLES}"), len(train))
n_eval = min(int("${PHASE0_EVAL_SAMPLES}"), len(test))

train_s = train.sample(n=n_train, random_state=seed) if n_train < len(train) else train
eval_s = test.sample(n=n_eval, random_state=seed) if n_eval < len(test) else test
if "data_source" in train.columns:
    print("train data_source counts:\n", train["data_source"].value_counts().head())

train_s.to_parquet(phase0 / "train.parquet", index=False)
eval_s.to_parquet(phase0 / "test.parquet", index=False)

tiny_n = min(32, len(train_s))
tiny_e = min(32, len(eval_s))
train_s.head(tiny_n).to_parquet(phase0 / "train_tiny.parquet", index=False)
eval_s.head(tiny_e).to_parquet(phase0 / "test_tiny.parquet", index=False)

meta = {
    "seed": seed,
    "full_train": len(train),
    "full_test": len(test),
    "phase0_train": len(train_s),
    "phase0_eval": len(eval_s),
    "tiny_train": tiny_n,
    "tiny_eval": tiny_e,
    "source": "local_raw_preferred",
}
(phase0 / "manifest.json").write_text(json.dumps(meta, indent=2))
print(json.dumps(meta, indent=2))
PY

echo "[prepare] done -> ${OUT_DIR} and ${PHASE0_DIR}"
