#!/usr/bin/env python3
"""Quick smoke: retriever + tiny concurrent E03."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.record_sink import RecordSink, write_json
from src.eval.run_e03 import episode_to_record, load_rows
from src.eval.search_r1_harness import SearchR1Config, batch_search, run_episodes_batched


def main() -> None:
    url = os.environ.get("RETRIEVER_URL", "http://127.0.0.1:8000/retrieve")
    docs = url.rsplit("/", 1)[0] + "/docs"
    r = requests.get(docs, timeout=5)
    print(f"[smoke] docs={r.status_code}", flush=True)
    assert r.status_code == 200

    out = batch_search(url, ["ping", "capital of France"], topk=1, max_retries=2)
    print(f"[smoke] batch_search n={len(out)}", flush=True)
    assert len(out) == 2

    model_path = os.environ.get(
        "BASE_MODEL_PATH", str(ROOT / "models" / "Qwen2.5-3B-Instruct")
    )
    data = ROOT / "data/raw/nq_hotpotqa_train/test.parquet"
    out_dir = ROOT / "outputs/phase0/e03_smoke_concurrent"
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "e03_records.jsonl"
    if records_path.exists():
        records_path.unlink()

    rows = load_rows(str(data), max_samples=4, seed=42)
    print(f"[smoke] e03 n={len(rows)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = SearchR1Config(
        max_turns=2,
        max_response_length=128,
        max_obs_length=256,
        topk=2,
        search_url=url,
        batch_size=2,
        search_workers=2,
        max_retries=3,
    )

    t0 = time.time()
    with RecordSink(records_path) as sink:

        def on_complete(i, ep):
            rec = episode_to_record(rows[i], ep)
            sink.write(rec)
            print(
                f"[smoke] flushed {len(sink.records)}/{len(rows)} "
                f"ans={rec.get('extracted_answer')!r} em={rec['em']}",
                flush=True,
            )

        run_episodes_batched(
            model, tokenizer, [r["prompt"] for r in rows], cfg, on_complete=on_complete
        )

    recs = [json.loads(l) for l in records_path.read_text().splitlines() if l.strip()]
    summary = {
        "n": len(recs),
        "em": sum(r["em"] for r in recs) / max(len(recs), 1),
        "seconds": time.time() - t0,
        "avg_search": sum(r["search_turns"] for r in recs) / max(len(recs), 1),
    }
    write_json(out_dir / "e03_summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    assert len(recs) == len(rows), f"expected {len(rows)} flushed rows, got {len(recs)}"
    print("[smoke] OK", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
