#!/usr/bin/env python3
"""E03: Search-R1 (w/o RL) — batched generation/retrieval + incremental jsonl flush."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.record_sink import RecordSink, write_json
from src.eval.search_r1_harness import EpisodeResult, SearchR1Config, run_episodes_batched
from src.reward.answer_reward import answer_reward, token_f1
from src.utils.normalize import as_answer_list


def _to_messages(prompt_obj) -> List[Dict[str, str]]:
    if hasattr(prompt_obj, "tolist"):
        prompt_obj = prompt_obj.tolist()
    if isinstance(prompt_obj, dict):
        return [{"role": prompt_obj["role"], "content": prompt_obj["content"]}]
    assert isinstance(prompt_obj, list) and prompt_obj, "empty prompt"
    out = []
    for m in prompt_obj:
        if isinstance(m, dict):
            out.append({"role": m["role"], "content": m["content"]})
        else:
            raise TypeError(type(m))
    return out


def _ground_truth(row) -> Any:
    rm = row.get("reward_model")
    if isinstance(rm, dict) and "ground_truth" in rm:
        return rm["ground_truth"]
    return row.get("golden_answers", row.get("ground_truth"))


def load_rows(path: str, max_samples: int, seed: int) -> List[Dict[str, Any]]:
    df = pd.read_parquet(path)

    def is_official_prompt(p) -> bool:
        try:
            msgs = _to_messages(p)
        except Exception:
            return False
        text = " ".join(m["content"] for m in msgs)
        return "<search>" in text and "<answer>" in text and "Question:" in text

    mask = df["prompt"].map(is_official_prompt) if "prompt" in df.columns else None
    if mask is not None and mask.any():
        df = df[mask].copy()
        print(f"[e03] kept {len(df)} rows with official Search-R1 prompt", flush=True)
    else:
        raise RuntimeError(
            "No official Search-R1 prompts found. "
            "Use data/raw/nq_hotpotqa_train/*.parquet (not verl-agent rewritten prompts)."
        )

    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=seed)

    rows = []
    for _, row in df.iterrows():
        question = row.get("question")
        if question is None and isinstance(row.get("extra_info"), dict):
            question = row["extra_info"].get("question")
        rows.append(
            {
                "question": str(question or ""),
                "ground_truth": _ground_truth(row),
                "data_source": str(row.get("data_source", "")),
                "prompt": _to_messages(row["prompt"]),
            }
        )
    return rows


def episode_to_record(row: Dict[str, Any], ep: EpisodeResult) -> Dict[str, Any]:
    pred_for_metric = ep.extracted_answer or ""
    em = answer_reward(f"<answer>{pred_for_metric}</answer>", row["ground_truth"])
    f1 = token_f1(f"<answer>{pred_for_metric}</answer>", row["ground_truth"])
    total_actions = ep.valid_actions + ep.invalid_actions
    return {
        "question": row["question"],
        "ground_truth": row["ground_truth"],
        "data_source": row["data_source"],
        "prediction": ep.prediction_text,
        "extracted_answer": ep.extracted_answer,
        "gold_answers": as_answer_list(row["ground_truth"]),
        "em": em,
        "f1": f1,
        "search_turns": ep.search_turns,
        "valid_actions": ep.valid_actions,
        "invalid_actions": ep.invalid_actions,
        "valid_action_rate": (ep.valid_actions / total_actions) if total_actions else 1.0,
        "answered": ep.answered,
        "generated_tokens": ep.generated_tokens,
        "trajectory": ep.trajectory,
    }


def build_summary(records: List[Dict[str, Any]], model: str, elapsed: float, cfg: SearchR1Config) -> Dict[str, Any]:
    n = max(len(records), 1)
    return {
        "method": "E03_Search-R1_wo_RL",
        "model": model,
        "n": len(records),
        "seconds": elapsed,
        "qa": {
            "em": sum(r["em"] for r in records) / n,
            "f1": sum(r["f1"] for r in records) / n,
        },
        "agent": {
            "search_usage_rate": sum(1 for r in records if r["search_turns"] > 0) / n,
            "avg_search_turns": sum(r["search_turns"] for r in records) / n,
            "valid_action_rate": sum(r["valid_action_rate"] for r in records) / n,
            "answer_completion_rate": sum(1 for r in records if r["answered"]) / n,
            "avg_generated_tokens": sum(r["generated_tokens"] for r in records) / n,
        },
        "config": {
            "max_turns": cfg.max_turns,
            "max_response_length": cfg.max_response_length,
            "max_obs_length": cfg.max_obs_length,
            "topk": cfg.topk,
            "batch_size": cfg.batch_size,
            "search_workers": cfg.search_workers,
            "max_retries": cfg.max_retries,
            "greedy": True,
            "prompt": "official_search_r1_from_parquet",
            "concurrent": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E03 Search-R1 w/o RL evaluation (batched)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", required=True, help="parquet with official prompt field")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--search-url", default="http://127.0.0.1:8000/retrieve")
    parser.add_argument("--topk", type=int, default=3)
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--max-response-length", type=int, default=500)
    parser.add_argument("--max-obs-length", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--search-workers", type=int, default=8)
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Retries only for concurrency-induced retrieve/LLM failures",
    )
    parser.add_argument(
        "--shard-id",
        type=int,
        default=0,
        help="0-based shard index after seeded sampling (for multi-GPU data parallel eval)",
    )
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split sampled rows into this many contiguous shards; each GPU runs one shard",
    )
    args = parser.parse_args()
    if args.num_shards < 1:
        raise SystemExit("--num-shards must be >= 1")
    if not (0 <= args.shard_id < args.num_shards):
        raise SystemExit(f"--shard-id must be in [0, {args.num_shards})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "e03_records.jsonl"
    # Fresh run: truncate previous file if reusing same dir
    if records_path.exists():
        records_path.unlink()

    rows = load_rows(args.data, args.max_samples, args.seed)
    n_full = len(rows)
    if args.num_shards > 1:
        start = args.shard_id * n_full // args.num_shards
        end = (args.shard_id + 1) * n_full // args.num_shards
        rows = rows[start:end]
    print(
        f"[e03] evaluating n={len(rows)}/{n_full} "
        f"shard={args.shard_id}/{args.num_shards} model={args.model} "
        f"batch_size={args.batch_size} search_workers={args.search_workers} "
        f"max_retries={args.max_retries} cuda={os.environ.get('CUDA_VISIBLE_DEVICES')}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    # One visible GPU per process → full replica on cuda:0 (not model-parallel shard).
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = SearchR1Config(
        max_turns=args.max_turns,
        max_response_length=args.max_response_length,
        max_obs_length=args.max_obs_length,
        topk=args.topk,
        search_url=args.search_url,
        batch_size=args.batch_size,
        search_workers=args.search_workers,
        max_retries=args.max_retries,
    )

    t0 = time.time()
    completed = 0

    with RecordSink(records_path) as sink:

        def on_complete(local_idx: int, ep: EpisodeResult) -> None:
            nonlocal completed
            rec = episode_to_record(rows[local_idx], ep)
            sink.write(rec)
            completed += 1
            em_so_far = sum(r["em"] for r in sink.records) / len(sink.records)
            avg_search = sum(r["search_turns"] for r in sink.records) / len(sink.records)
            print(
                f"[e03] {completed}/{len(rows)} em={em_so_far:.3f} "
                f"avg_search={avg_search:.2f} last_ans={rec.get('extracted_answer')!r} "
                f"q={rec['question'][:80]!r}",
                flush=True,
            )
            # live summary for monitoring
            live = build_summary(sink.records, args.model, time.time() - t0, cfg)
            write_json(out_dir / "e03_summary.live.json", live)

        # One active pool; generation is chunked by batch_size inside the harness.
        # Episodes that finish early flush immediately while others keep rolling.
        run_episodes_batched(
            model,
            tokenizer,
            [r["prompt"] for r in rows],
            cfg,
            on_complete=on_complete,
        )

        records = list(sink.records)

    elapsed = time.time() - t0
    summary = build_summary(records, args.model, elapsed, cfg)
    write_json(out_dir / "e03_summary.json", summary)
    samples = [r for r in records if r.get("search_turns", 0) > 0][:3]
    if len(samples) < 3:
        samples += [r for r in records if r not in samples][: 3 - len(samples)]
    write_json(out_dir / "e03_sample_trajectories.json", samples)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    main()
