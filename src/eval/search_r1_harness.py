"""Search-R1 Agent Harness (E03/E04 shared), aligned with official LLMGenerationManager.

Supports:
- Batched HF generation with stop at </search> / </answer>
- Batched / concurrent retrieval
- Per-episode completion callback for immediate disk flush
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import requests
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from src.eval.hf_generate import generate_batch, generate_one
from src.eval.retry_utils import is_retryable_retrieve_error, retry_call


INVALID_ACTION_OBS = (
    "\nMy previous action is invalid. "
    "If I want to search, I should put the query between <search> and </search>. "
    "If I want to give the final answer, I should put the answer between <answer> and </answer>. "
    "Let me try again.\n"
)


@dataclass
class SearchR1Config:
    max_turns: int = 4
    max_response_length: int = 500
    max_obs_length: int = 500
    max_prompt_length: int = 4096
    topk: int = 3
    search_url: str = "http://127.0.0.1:8000/retrieve"
    batch_size: int = 8
    search_workers: int = 8
    max_retries: int = 3


@dataclass
class EpisodeResult:
    prediction_text: str
    extracted_answer: Optional[str]
    search_turns: int
    valid_actions: int
    invalid_actions: int
    generated_tokens: int
    trajectory: List[Dict[str, Any]] = field(default_factory=list)
    answered: bool = False


@dataclass
class _EpisodeState:
    idx: int
    prompt_messages: List[Dict[str, str]]
    prompt_text: str
    context: str
    trajectory: List[Dict[str, Any]] = field(default_factory=list)
    search_turns: int = 0
    valid_actions: int = 0
    invalid_actions: int = 0
    generated_tokens: int = 0
    full_model_text: str = ""
    answered: bool = False
    done: bool = False


def postprocess_response(text: str) -> str:
    """Mirror Search-R1 `_postprocess_responses` string truncation."""
    if "</search>" in text:
        return text.split("</search>")[0] + "</search>"
    if "</answer>" in text:
        return text.split("</answer>")[0] + "</answer>"
    return text


def parse_action(text: str) -> Tuple[Optional[str], str]:
    """Mirror Search-R1 `postprocess_predictions` for a single string."""
    match = re.search(r"<(search|answer)>(.*?)</\1>", text, flags=re.DOTALL)
    if not match:
        return None, ""
    return match.group(1), match.group(2).strip()


def passages_to_string(retrieval_result: List[Any]) -> str:
    """Mirror Search-R1 `_passages2string`."""
    format_reference = ""
    for idx, doc_item in enumerate(retrieval_result):
        if isinstance(doc_item, dict):
            document = doc_item.get("document") or doc_item
            if isinstance(document, dict):
                content = str(document.get("contents") or document.get("text") or "")
            else:
                content = str(document)
        else:
            content = str(doc_item)
        lines = content.split("\n")
        title = lines[0] if lines else ""
        text = "\n".join(lines[1:]) if len(lines) > 1 else content
        format_reference += f"Doc {idx + 1}(Title: {title}) {text}\n"
    return format_reference


def _search_one(search_url: str, query: str, topk: int, max_retries: int = 3) -> str:
    """Single-query retrieve compatible with verl-agent server (with retries)."""

    def _once() -> str:
        one = {"query": query, "topk": topk, "return_scores": True}
        r = requests.post(search_url, json=one, timeout=120)
        r.raise_for_status()
        data = r.json()
        result = data.get("result") if isinstance(data, dict) else data
        item = result[0] if isinstance(result, list) and result else result
        return passages_to_string(item)

    return retry_call(
        _once,
        is_retryable=is_retryable_retrieve_error,
        max_retries=max_retries,
        what="retrieve_one",
    )


def _batch_search_once(search_url: str, queries: List[str], topk: int) -> Optional[List[str]]:
    """Try native batch API. Returns None if server only accepts singular query (422)."""
    payload = {"queries": queries, "topk": topk, "return_scores": True}
    resp = requests.post(search_url, json=payload, timeout=180)
    if resp.status_code == 422:
        return None
    resp.raise_for_status()
    data = resp.json()
    results = data.get("result") if isinstance(data, dict) else data
    if results is None:
        raise RuntimeError(f"Unexpected retrieve response: {data}")
    out = [passages_to_string(item) for item in results]
    if len(out) != len(queries):
        raise RuntimeError(f"batch_search size mismatch: {len(out)} vs {len(queries)}")
    return out


def batch_search(
    search_url: str,
    queries: List[str],
    topk: int,
    search_workers: int = 8,
    max_retries: int = 3,
) -> List[str]:
    """Retrieve for many queries.

    Prefer official/batch `queries` API; fall back to concurrent singular `query`.
    Retries only concurrency/transient retrieve failures.
    """
    if not queries:
        return []

    def _try_batch() -> Optional[List[str]]:
        return _batch_search_once(search_url, queries, topk)

    try:
        batched = retry_call(
            _try_batch,
            is_retryable=is_retryable_retrieve_error,
            max_retries=max_retries,
            what=f"retrieve_batch(n={len(queries)})",
        )
        if batched is not None:
            return batched
    except Exception as exc:
        # If batch path keeps failing with retryable errors, fall through to singular.
        if not is_retryable_retrieve_error(exc):
            raise
        print(
            f"[retry] retrieve_batch exhausted -> singular fallback ({type(exc).__name__})",
            flush=True,
        )

    # Concurrent singular fallback
    workers = max(1, min(search_workers, len(queries)))
    out: List[Optional[str]] = [None] * len(queries)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(_search_one, search_url, q, topk, max_retries): i
            for i, q in enumerate(queries)
        }
        for fut in as_completed(futs):
            i = futs[fut]
            out[i] = fut.result()
    return [x if x is not None else "" for x in out]


def truncate_obs(tokenizer: PreTrainedTokenizerBase, obs: str, max_obs_length: int) -> str:
    ids = tokenizer(obs, add_special_tokens=False)["input_ids"]
    if len(ids) <= max_obs_length:
        return obs
    return tokenizer.decode(ids[:max_obs_length], skip_special_tokens=True)


def extract_solution_official(solution_str: str) -> Optional[str]:
    """Official qa_em.extract_solution: need >=2 <answer> tags, take the last."""
    matches = list(re.finditer(r"<answer>(.*?)</answer>", solution_str, flags=re.DOTALL))
    if len(matches) <= 1:
        return None
    return matches[-1].group(1).strip()


def build_initial_prompt(
    tokenizer: PreTrainedTokenizerBase,
    prompt_messages: List[Dict[str, str]],
) -> str:
    """Apply chat template once; do not wrap again later."""
    messages = []
    for m in prompt_messages:
        if isinstance(m, dict):
            messages.append({"role": m["role"], "content": m["content"]})
        else:
            raise TypeError(f"Unexpected prompt message type: {type(m)}")
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def _finalize_state(state: _EpisodeState) -> EpisodeResult:
    solution_str = state.prompt_text + state.full_model_text
    extracted = extract_solution_official(solution_str)
    if extracted is None:
        matches = list(
            re.finditer(r"<answer>(.*?)</answer>", state.full_model_text, flags=re.DOTALL)
        )
        if matches:
            extracted = matches[-1].group(1).strip()
    return EpisodeResult(
        prediction_text=state.full_model_text,
        extracted_answer=extracted,
        search_turns=state.search_turns,
        valid_actions=state.valid_actions,
        invalid_actions=state.invalid_actions,
        generated_tokens=state.generated_tokens,
        trajectory=state.trajectory,
        answered=state.answered or (extracted is not None),
    )


def _apply_step(
    state: _EpisodeState,
    raw: str,
    ntok: int,
    tokenizer: PreTrainedTokenizerBase,
    config: SearchR1Config,
    do_search: bool,
) -> Optional[str]:
    """Apply one model response. Returns search query if retrieval is needed."""
    state.generated_tokens += ntok
    resp = postprocess_response(raw)
    state.full_model_text += resp
    state.trajectory.append({"role": "assistant", "content": resp, "raw": raw})

    action, content = parse_action(resp)
    if action == "answer":
        state.valid_actions += 1
        state.answered = True
        state.context = state.context + resp
        state.done = True
        return None
    if action == "search":
        state.valid_actions += 1
        if do_search:
            state.search_turns += 1
            # stash response so we can append obs after retrieval
            state.context = state.context + resp
            return content
        obs = "\n\n<information></information>\n\n"
        state.trajectory.append({"role": "observation", "content": obs, "query": content})
        state.context = state.context + resp + obs
        return None

    state.invalid_actions += 1
    obs = INVALID_ACTION_OBS
    state.trajectory.append({"role": "observation", "content": obs, "invalid": True})
    state.context = state.context + resp + obs
    return None


def _attach_search_obs(
    state: _EpisodeState,
    query: str,
    docs: str,
    tokenizer: PreTrainedTokenizerBase,
    config: SearchR1Config,
) -> None:
    obs = f"\n\n<information>{docs.strip()}</information>\n\n"
    obs = truncate_obs(tokenizer, obs, config.max_obs_length)
    state.trajectory.append({"role": "observation", "content": obs, "query": query})
    state.context = state.context + obs


def run_episodes_batched(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt_messages_list: Sequence[List[Dict[str, str]]],
    config: SearchR1Config,
    on_complete: Optional[Callable[[int, EpisodeResult], None]] = None,
) -> List[EpisodeResult]:
    """Run many Search-R1 episodes with batched generation + batched retrieval.

    Completed episodes invoke `on_complete(local_idx, result)` immediately.
    """
    states: List[_EpisodeState] = []
    for i, msgs in enumerate(prompt_messages_list):
        prompt_text = "".join(m.get("content", "") for m in msgs)
        ctx = build_initial_prompt(tokenizer, msgs)
        st = _EpisodeState(
            idx=i,
            prompt_messages=msgs,
            prompt_text=prompt_text,
            context=ctx,
            trajectory=[{"role": "prompt", "content": msgs}],
        )
        states.append(st)

    results: List[Optional[EpisodeResult]] = [None] * len(states)

    def emit_done(state: _EpisodeState) -> None:
        if results[state.idx] is not None:
            return
        ep = _finalize_state(state)
        results[state.idx] = ep
        if on_complete is not None:
            on_complete(state.idx, ep)

    def step_active(active: List[_EpisodeState], do_search: bool) -> None:
        # Chunked generation to respect config.batch_size
        for start in range(0, len(active), config.batch_size):
            chunk = active[start : start + config.batch_size]
            gens = generate_batch(
                model,
                tokenizer,
                [s.context for s in chunk],
                config.max_response_length,
                max_retries=config.max_retries,
            )
            pending_search: List[Tuple[_EpisodeState, str]] = []
            for state, (raw, ntok) in zip(chunk, gens):
                query = _apply_step(state, raw, ntok, tokenizer, config, do_search=do_search)
                if state.done:
                    emit_done(state)
                elif query is not None:
                    pending_search.append((state, query))

            if pending_search:
                docs_list = batch_search(
                    config.search_url,
                    [q for _, q in pending_search],
                    config.topk,
                    search_workers=config.search_workers,
                    max_retries=config.max_retries,
                )
                for (state, query), docs in zip(pending_search, docs_list):
                    _attach_search_obs(state, query, docs, tokenizer, config)

    # Regular interaction loop (active set shrinks as episodes finish)
    for _ in range(config.max_turns):
        active = [s for s in states if not s.done]
        if not active:
            break
        step_active(active, do_search=True)

    # Final rollout without search
    active = [s for s in states if not s.done]
    if active:
        step_active(active, do_search=False)
        for s in active:
            if not s.done:
                s.done = True
                emit_done(s)

    # Safety: finalize any remaining
    for s in states:
        if results[s.idx] is None:
            s.done = True
            emit_done(s)

    return [r for r in results if r is not None]


@torch.no_grad()
def generate_once(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    context: str,
    max_new_tokens: int,
) -> Tuple[str, int]:
    return generate_one(model, tokenizer, context, max_new_tokens)


def run_episode(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt_messages: List[Dict[str, str]],
    config: SearchR1Config,
) -> EpisodeResult:
    """Single-episode wrapper (sequential). Prefer run_episodes_batched."""
    return run_episodes_batched(model, tokenizer, [prompt_messages], config)[0]
