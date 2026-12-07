#!/usr/bin/env python3
"""Phase0 baselines: Direct LLM / Naive RAG with batched gen + concurrent retrieve + live flush."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.hf_generate import generate_batch
from src.eval.metrics import aggregate_agent_metrics, aggregate_qa_metrics
from src.eval.record_sink import RecordSink, write_json
from src.eval.search_r1_harness import batch_search
from src.reward.answer_reward import answer_reward
from src.utils.normalize import as_answer_list, extract_answer


SYSTEM_DIRECT = "You are a helpful assistant. Answer the question concisely."
SYSTEM_RAG = (
    "You are a helpful assistant. Use the provided documents to answer the question. "
    "Put the final answer inside <answer>...</answer>."
)


def load_rows(path: str, max_samples: int, seed: int) -> List[Dict[str, Any]]:
    df = pd.read_parquet(path)
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed)
    rows = []
    for _, row in df.iterrows():
        question = row.get("question")
        if question is None and isinstance(row.get("extra_info"), dict):
            question = row["extra_info"].get("question")
        if question is None and isinstance(row.get("prompt"), list):
            for msg in row["prompt"]:
                if isinstance(msg, dict) and msg.get("role") == "user":
                    question = msg.get("content")
        reward = row.get("reward_model")
        if isinstance(reward, dict):
            gt = reward.get("ground_truth")
        else:
            gt = row.get("golden_answers", row.get("ground_truth"))
        rows.append(
            {
                "question": str(question or ""),
                "ground_truth": gt,
                "data_source": str(row.get("data_source", "")),
            }
        )
    return rows


class LocalLLM:
    def __init__(self, model_path: str, max_new_tokens: int = 512):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        self.max_new_tokens = max_new_tokens
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def chat_batch(
        self,
        messages_batch: List[List[Dict[str, str]]],
        stop_strings: List[str] | None = None,
        max_retries: int = 3,
    ) -> List[Tuple[str, int]]:
        texts = [
            self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            for messages in messages_batch
        ]
        return generate_batch(
            self.model,
            self.tokenizer,
            texts,
            self.max_new_tokens,
            stop_strings=stop_strings,
            max_retries=max_retries,
        )


def format_docs_from_passages(passage_blob: str) -> str:
    # batch_search already returns Search-R1 style "Doc i(Title: ...) ..."
    return passage_blob.strip()


def run_direct_batched(
    llm: LocalLLM,
    rows: List[Dict[str, Any]],
    batch_size: int,
    sink: RecordSink,
    method: str,
    max_retries: int = 3,
) -> None:
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        messages_batch = [
            [
                {"role": "system", "content": SYSTEM_DIRECT},
                {
                    "role": "user",
                    "content": r["question"]
                    + "\nPut the final answer in <answer>...</answer>.",
                },
            ]
            for r in chunk
        ]
        gens = llm.chat_batch(
            messages_batch, stop_strings=["</answer>"], max_retries=max_retries
        )
        for row, messages, (pred, ntok) in zip(chunk, messages_batch, gens):
            result = {
                "prediction": pred,
                "search_turns": 0,
                "valid_action_rate": 1.0,
                "repeated_search_rate": 0.0,
                "generated_tokens": ntok,
                "trajectory": messages + [{"role": "assistant", "content": pred}],
            }
            rec = {
                **row,
                **result,
                "em": answer_reward(result["prediction"], row["ground_truth"]),
                "extracted_answer": extract_answer(result["prediction"]),
                "gold_answers": as_answer_list(row["ground_truth"]),
            }
            sink.write(rec)
            n = len(sink.records)
            if n == 1 or n % 10 == 0:
                print(
                    f"[{method}] {n} done em_so_far={aggregate_qa_metrics(sink.records)['em']:.3f}",
                    flush=True,
                )


def run_rag_batched(
    llm: LocalLLM,
    rows: List[Dict[str, Any]],
    search_url: str,
    topk: int,
    batch_size: int,
    search_workers: int,
    sink: RecordSink,
    method: str,
    max_retries: int = 3,
) -> None:
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        # concurrent / batched retrieval for the whole chunk
        docs_list = batch_search(
            search_url,
            [r["question"] for r in chunk],
            topk,
            search_workers=search_workers,
            max_retries=max_retries,
        )
        messages_batch = []
        for row, docs in zip(chunk, docs_list):
            context = format_docs_from_passages(docs)
            messages_batch.append(
                [
                    {"role": "system", "content": SYSTEM_RAG},
                    {
                        "role": "user",
                        "content": f"Question: {row['question']}\n\nDocuments:\n{context}\n\nAnswer:",
                    },
                ]
            )
        gens = llm.chat_batch(
            messages_batch, stop_strings=["</answer>"], max_retries=max_retries
        )
        for row, messages, docs, (pred, ntok) in zip(chunk, messages_batch, docs_list, gens):
            result = {
                "prediction": pred,
                "search_turns": 1,
                "valid_action_rate": 1.0,
                "repeated_search_rate": 0.0,
                "generated_tokens": ntok,
                "retrieved_docs": docs,
                "trajectory": messages + [{"role": "assistant", "content": pred}],
            }
            rec = {
                **row,
                **result,
                "em": answer_reward(result["prediction"], row["ground_truth"]),
                "extracted_answer": extract_answer(result["prediction"]),
                "gold_answers": as_answer_list(row["ground_truth"]),
            }
            sink.write(rec)
            n = len(sink.records)
            if n == 1 or n % 10 == 0:
                print(
                    f"[{method}] {n} done em_so_far={aggregate_qa_metrics(sink.records)['em']:.3f}",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["direct", "rag", "react"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-url", default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--search-workers", type=int, default=8)
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Retries only for concurrency-induced retrieve/LLM failures",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.method == "react":
        raise SystemExit(
            "Custom ReAct baseline is deprecated for E03.\n"
            "Use: bash scripts/05_run_e03.sh\n"
            "It loads official Search-R1 prompts + harness (method_e03_e04.md)."
        )

    rows = load_rows(args.data, args.max_samples, args.seed)
    print(
        f"[{args.method}] n={len(rows)} batch_size={args.batch_size} "
        f"search_workers={args.search_workers}",
        flush=True,
    )
    llm = LocalLLM(args.model, max_new_tokens=args.max_new_tokens)

    records_path = out_dir / f"{args.method}_records.jsonl"
    if records_path.exists():
        records_path.unlink()

    t0 = time.time()
    with RecordSink(records_path) as sink:
        if args.method == "direct":
            run_direct_batched(
                llm, rows, args.batch_size, sink, args.method, max_retries=args.max_retries
            )
        else:
            run_rag_batched(
                llm,
                rows,
                args.search_url,
                args.topk,
                args.batch_size,
                args.search_workers,
                sink,
                args.method,
                max_retries=args.max_retries,
            )
        records = list(sink.records)

    elapsed = time.time() - t0
    summary = {
        "method": args.method,
        "model": args.model,
        "n": len(records),
        "seconds": elapsed,
        "qa": aggregate_qa_metrics(records),
        "agent": aggregate_agent_metrics(records),
        "config": {
            "batch_size": args.batch_size,
            "search_workers": args.search_workers,
            "max_retries": args.max_retries,
            "concurrent": True,
        },
    }
    write_json(out_dir / f"{args.method}_summary.json", summary)
    samples = [r for r in records if r.get("trajectory")][:5]
    write_json(out_dir / f"{args.method}_sample_trajectories.json", samples)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
