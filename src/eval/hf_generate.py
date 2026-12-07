"""Batched HF generation helpers with stop-tag support + concurrent-failure retries."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.eval.retry_utils import cuda_empty_cache, is_retryable_llm_error, retry_call

STOP_TAGS = ("</search>", "</answer>")


def _generate_batch_once(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    contexts: Sequence[str],
    max_new_tokens: int,
    stop_strings: Optional[Sequence[str]],
    max_input_length: int,
) -> List[Tuple[str, int]]:
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        enc = tokenizer(
            list(contexts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_length,
            add_special_tokens=False,
        )
    finally:
        tokenizer.padding_side = prev_side

    device = next(model.parameters()).device
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    if stop_strings:
        gen_kwargs["stop_strings"] = list(stop_strings)
        gen_kwargs["tokenizer"] = tokenizer

    out = model.generate(**gen_kwargs)

    results: List[Tuple[str, int]] = []
    for i in range(out.shape[0]):
        gen_ids = out[i][input_ids.shape[-1] :]
        if tokenizer.pad_token_id is not None:
            nonempty = gen_ids != tokenizer.pad_token_id
            if nonempty.any():
                last = int(nonempty.nonzero()[-1]) + 1
                gen_ids = gen_ids[:last]
            else:
                gen_ids = gen_ids[:0]
        text = tokenizer.decode(gen_ids, skip_special_tokens=True)
        results.append((text, int(gen_ids.numel())))
    return results


@torch.no_grad()
def generate_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    contexts: Sequence[str],
    max_new_tokens: int,
    stop_strings: Optional[Sequence[str]] = STOP_TAGS,
    max_input_length: int = 6000,
    max_retries: int = 3,
) -> List[Tuple[str, int]]:
    """Generate for a batch of contexts. Returns [(text, n_tokens), ...].

    On concurrency-induced CUDA/OOM failures: empty cache and retry; if still
    failing on OOM with batch>1, split the batch and retry halves.
    """
    if not contexts:
        return []

    def _run(batch: Sequence[str]) -> List[Tuple[str, int]]:
        def _once() -> List[Tuple[str, int]]:
            return _generate_batch_once(
                model, tokenizer, batch, max_new_tokens, stop_strings, max_input_length
            )

        def _on_retry(attempt: int, exc: BaseException) -> None:
            print(
                f"[retry] llm_generate batch={len(batch)} attempt={attempt} "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            cuda_empty_cache()

        try:
            return retry_call(
                _once,
                is_retryable=is_retryable_llm_error,
                max_retries=max_retries,
                base_delay=0.75,
                what=f"llm_generate(n={len(batch)})",
                on_retry=_on_retry,
            )
        except Exception as exc:
            # Last-resort for OOM under large concurrent batches: split.
            if len(batch) > 1 and is_retryable_llm_error(exc) and (
                isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
            ):
                cuda_empty_cache()
                mid = len(batch) // 2
                print(
                    f"[retry] llm_generate OOM -> split {len(batch)} into {mid}+{len(batch)-mid}",
                    flush=True,
                )
                return _run(batch[:mid]) + _run(batch[mid:])
            raise

    return _run(contexts)


@torch.no_grad()
def generate_one(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    context: str,
    max_new_tokens: int,
    stop_strings: Optional[Sequence[str]] = STOP_TAGS,
    max_retries: int = 3,
) -> Tuple[str, int]:
    return generate_batch(
        model,
        tokenizer,
        [context],
        max_new_tokens,
        stop_strings=stop_strings,
        max_retries=max_retries,
    )[0]
