#!/usr/bin/env python
"""Merge a verl-agent FSDP2 checkpoint (E05) into a HuggingFace model.

The verl-agent checkpoint stores `model_world_size_4_rank_{i}.pt` per rank,
each holding the FSDP2-sharded state dict as DTensor(Shard(dim=0)). This script
gathers the 4 shards into full tensors and writes a standard HF model
(safetensors + config + tokenizer) that AutoModelForCausalLM can load.

Run with the verl-agent env (torch>=2.8, has torch.distributed.tensor.DTensor).
"""
import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

TOKENIZER_FILES = [
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
    "special_tokens_map.json", "added_tokens.json", "generation_config.json",
    "chat_template.jinja",
]


def load_merged_state_dict(ckpt_actor_dir: Path):
    rank_paths = sorted(ckpt_actor_dir.glob("model_world_size_*_rank_*.pt"))
    assert len(rank_paths) >= 1, f"no model shards in {ckpt_actor_dir}"
    rank_paths = sorted(
        rank_paths,
        key=lambda p: int(p.stem.rsplit("_rank_", 1)[1]),
    )
    print(f"[merge] shards: {[p.name for p in rank_paths]}", flush=True)

    shards = [torch.load(p, map_location="cpu", weights_only=False) for p in rank_paths]
    keys = list(shards[0].keys())
    merged = {}
    for k in keys:
        tensors = []
        placement = None
        for sd in shards:
            v = sd[k]
            if type(v).__name__ == "DTensor":
                placement = v._spec.placements
                tensors.append(v._local_tensor)
            else:  # already a plain full tensor
                tensors.append(v)
        if placement is not None and str(placement) != "(Shard(dim=0),)":
            # Defensive: only Shard(0) is expected for this run.
            from torch.distributed.tensor import Replicate
            if all(p.is_replicate() for p in placement):
                merged[k] = tensors[0].contiguous()
                continue
            raise RuntimeError(f"unexpected placement {placement} for {k}")
        merged[k] = torch.cat(tensors, dim=0).contiguous()
    # free shards
    del shards
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="checkpoint actor dir (contains model_world_size_*)")
    ap.add_argument("--out", required=True, help="output HF model dir")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float32"])
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    sd = load_merged_state_dict(ckpt)

    # tie-word-embeddings handling
    cfg = json.loads((ckpt / "config.json").read_text())
    emb = sd.get("model.embed_tokens.weight")
    lm = sd.get("lm_head.weight")
    tied = False
    if emb is not None and lm is not None:
        tied = torch.allclose(emb.to(torch.float32), lm.to(torch.float32), atol=1e-6)
    if tied:
        print("[merge] lm_head == embed_tokens (tied); dropping lm_head.weight", flush=True)
        sd.pop("lm_head.weight", None)
        cfg["tie_word_embeddings"] = True
    else:
        cfg["tie_word_embeddings"] = False
    cfg["dtype"] = "float32" if args.dtype == "float32" else "bfloat16"

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    total = 0
    cast = {}
    for k, v in sd.items():
        v = v.to(dtype)
        total += v.numel()
        cast[k] = v

    save_file(cast, out / "model.safetensors", metadata={"format": "pt"})
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    for f in TOKENIZER_FILES:
        src = ckpt / f
        if src.exists():
            shutil.copy2(src, out / f)

    print(f"[merge] wrote {out} ({total/1e9:.2f}B params, dtype={args.dtype}, tied={tied})", flush=True)


if __name__ == "__main__":
    main()
