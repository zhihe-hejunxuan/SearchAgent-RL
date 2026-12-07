"""Retry helpers for concurrency-induced retrieve / LLM failures only."""

from __future__ import annotations

import random
import time
from typing import Callable, Optional, Sequence, TypeVar

import requests
import torch

T = TypeVar("T")

# HTTP statuses that commonly appear under concurrent load / transient server pressure.
_RETRYABLE_HTTP = {408, 425, 429, 500, 502, 503, 504}

# Exception types that indicate transient concurrent retrieve failures.
_RETRYABLE_REQUEST_EXC = (
    requests.exceptions.Timeout,
    requests.exceptions.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ProxyError,
)


def is_retryable_http_error(exc: BaseException) -> bool:
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        return exc.response.status_code in _RETRYABLE_HTTP
    return False


def is_retryable_retrieve_error(exc: BaseException) -> bool:
    if isinstance(exc, _RETRYABLE_REQUEST_EXC):
        return True
    if is_retryable_http_error(exc):
        return True
    # Some wrappers raise RuntimeError with status hints
    msg = str(exc).lower()
    if any(k in msg for k in ("timeout", "timed out", "connection reset", "temporarily")):
        return True
    return False


def is_retryable_llm_error(exc: BaseException) -> bool:
    """Only CUDA/contention-style generate failures — not logic bugs."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    name = type(exc).__name__
    msg = str(exc).lower()
    if "out of memory" in msg or "cuda" in msg and ("oom" in msg or "out of memory" in msg):
        return True
    # Transient driver / launch failures under shared GPU contention
    if isinstance(exc, RuntimeError) and any(
        k in msg for k in ("cuda", "cublas", "cudnn", "nccl", "device-side assert")
    ):
        # device-side assert is usually fatal; exclude it
        if "device-side assert" in msg:
            return False
        return True
    if name in {"CudaError", "CUDAError"}:
        return True
    return False


def retry_call(
    fn: Callable[[], T],
    *,
    is_retryable: Callable[[BaseException], bool],
    max_retries: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
    what: str = "op",
    on_retry: Optional[Callable[[int, BaseException], None]] = None,
) -> T:
    """Run fn with retries only when is_retryable(exc) is True."""
    attempts = max(0, int(max_retries)) + 1
    last: Optional[BaseException] = None
    for attempt in range(attempts):
        try:
            return fn()
        except BaseException as exc:  # noqa: BLE001 — narrow via is_retryable
            last = exc
            if attempt >= attempts - 1 or not is_retryable(exc):
                raise
            delay = min(max_delay, base_delay * (2**attempt))
            delay *= 0.5 + random.random()  # jitter
            if on_retry is not None:
                on_retry(attempt + 1, exc)
            else:
                print(
                    f"[retry] {what} attempt {attempt + 1}/{attempts - 1} "
                    f"after {type(exc).__name__}: {exc} ; sleep {delay:.2f}s",
                    flush=True,
                )
            time.sleep(delay)
    assert last is not None
    raise last


def cuda_empty_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
