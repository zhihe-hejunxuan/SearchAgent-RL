#!/usr/bin/env python3
"""Launch retrieval server with controlled FAISS GPU placement + batch /retrieve API.

wiki-18 e5 Flat index needs ~30GB FP16 plus large temporary buffers during
transfer. On a shared H20 node we shard across the GPUs listed in
CUDA_VISIBLE_DEVICES (recommended: 2,3) instead of a single card.

Upgrades /retrieve to accept either:
  {"query": "..."} or {"queries": ["...", "..."]}
"""

from __future__ import annotations

import inspect
import os
import runpy
import sys
from pathlib import Path
from typing import Any, List, Optional

import faiss
import torch
import uvicorn
from pydantic import BaseModel, model_validator


def _index_cpu_to_visible_gpus(index, co=None, ngpu=None):
    n = torch.cuda.device_count()
    if n <= 0:
        raise RuntimeError("No CUDA device visible for FAISS")

    if co is None:
        co = faiss.GpuMultipleClonerOptions()
        co.useFloat16 = True
        co.shard = n > 1
    else:
        if hasattr(co, "shard"):
            co.shard = n > 1
        if hasattr(co, "useFloat16"):
            co.useFloat16 = True

    print(
        f"[faiss] visible_gpus={n} cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"shard={getattr(co, 'shard', None)}"
    )

    if n == 1:
        # Single-card Flat needs ~30GB FP16; MultiClonerOptions + huge scratch OOMs on
        # shared H20. Use GpuClonerOptions + capped temp instead.
        res = faiss.StandardGpuResources()
        res.setTempMemory(8 * 1024 * 1024 * 1024)
        co1 = faiss.GpuClonerOptions()
        co1.useFloat16 = True
        print("[faiss] single-gpu path: GpuClonerOptions + temp=8GiB", flush=True)
        return faiss.index_cpu_to_gpu(res, 0, index, co1)

    return faiss.index_cpu_to_gpus_list(index, co=co, gpus=list(range(n)))


faiss.index_cpu_to_all_gpus = _index_cpu_to_visible_gpus


class BatchQueryRequest(BaseModel):
    query: Optional[str] = None
    queries: Optional[List[str]] = None
    topk: Optional[int] = None
    return_scores: bool = False

    @model_validator(mode="after")
    def _need_query(self):
        if not self.query and not self.queries:
            raise ValueError("Provide `query` or `queries`")
        return self


def _install_batch_retrieve(app, retriever: Any, config: Any) -> None:
    # Remove prior /retrieve routes (method-aware).
    kept = []
    for route in list(app.router.routes):
        path = getattr(route, "path", None)
        methods = getattr(route, "methods", None) or set()
        if path == "/retrieve" and ("POST" in methods or not methods):
            continue
        kept.append(route)
    app.router.routes = kept

    @app.post("/retrieve")
    def retrieve_endpoint(payload: BatchQueryRequest):
        topk = payload.topk or config.retrieval_topk
        qlist = payload.queries if payload.queries is not None else [payload.query]

        if payload.return_scores:
            results, scores = retriever.batch_search(
                query_list=qlist, num=topk, return_score=True
            )
            resp = []
            for docs, sc in zip(results, scores):
                combined = [
                    {"document": doc, "score": float(score)} for doc, score in zip(docs, sc)
                ]
                resp.append(combined)
        else:
            resp = retriever.batch_search(query_list=qlist, num=topk, return_score=False)
        return {"result": resp}

    print("[retriever] /retrieve supports query|queries batch API", flush=True)


_orig_uvicorn_run = uvicorn.run


def _patched_uvicorn_run(app, *args, **kwargs):
    retriever = None
    config = None
    frame = inspect.currentframe().f_back
    while frame is not None:
        if "retriever" in frame.f_locals and "config" in frame.f_locals:
            retriever = frame.f_locals["retriever"]
            config = frame.f_locals["config"]
            break
        frame = frame.f_back
    if retriever is None or config is None:
        raise RuntimeError("retriever/config not found in caller frame for batch /retrieve patch")

    _install_batch_retrieve(app, retriever, config)
    return _orig_uvicorn_run(app, *args, **kwargs)


uvicorn.run = _patched_uvicorn_run

server = (
    Path(__file__).resolve().parents[1]
    / "third_party"
    / "verl-agent"
    / "examples"
    / "search"
    / "retriever"
    / "retrieval_server.py"
)
sys.argv[0] = str(server)
runpy.run_path(str(server), run_name="__main__")
