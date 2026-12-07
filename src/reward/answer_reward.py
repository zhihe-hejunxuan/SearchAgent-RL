"""Answer EM reward (Search-R1 style) and Phase2 evidence hooks."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Set, Union

from src.utils.normalize import as_answer_list, extract_answer, normalize_answer


def answer_reward(prediction: str, ground_truth: Union[str, Iterable[str], dict]) -> float:
    pred = normalize_answer(extract_answer(prediction))
    golds = [normalize_answer(g) for g in as_answer_list(ground_truth)]
    if not pred or not golds:
        return 0.0
    return float(any(pred == g for g in golds))


def token_f1(prediction: str, ground_truth: Union[str, Iterable[str], dict]) -> float:
    pred_tokens = normalize_answer(extract_answer(prediction)).split()
    best = 0.0
    for gold in as_answer_list(ground_truth):
        gold_tokens = normalize_answer(gold).split()
        if not pred_tokens and not gold_tokens:
            best = max(best, 1.0)
            continue
        if not pred_tokens or not gold_tokens:
            continue
        common = set(pred_tokens) & set(gold_tokens)
        if not common:
            continue
        precision = len(common) / len(set(pred_tokens))
        recall = len(common) / len(set(gold_tokens))
        if precision + recall == 0:
            continue
        best = max(best, 2 * precision * recall / (precision + recall))
    return best


def evidence_coverage(retrieved_evidence: Sequence[str], gold_evidence: Sequence[str]) -> float:
    gold: Set[str] = {normalize_answer(x) for x in gold_evidence if x}
    if not gold:
        return 0.0
    got = {normalize_answer(x) for x in retrieved_evidence if x}
    return len(got & gold) / len(gold)


def information_gain(previous: Sequence[str], current: Sequence[str], gold: Sequence[str]) -> float:
    return evidence_coverage(current, gold) - evidence_coverage(previous, gold)


def compose_reward(
    answer: float,
    step_gains: Sequence[float] | None = None,
    search_count: int = 0,
    invalid_action_count: int = 0,
    alpha: float = 0.0,
    beta: float = 0.0,
    gamma: float = 0.0,
) -> float:
    """Phase2/3 composite reward. Phase0/1 should keep alpha=beta=gamma=0."""
    gain = sum(step_gains or [])
    return float(answer + alpha * gain - beta * search_count - gamma * invalid_action_count)


def effective_group_ratio(rewards: List[float], eps: float = 1e-8) -> float:
    """Fraction of groups that have non-zero reward variance (caller groups first)."""
    if len(rewards) <= 1:
        return 0.0
    mean = sum(rewards) / len(rewards)
    var = sum((r - mean) ** 2 for r in rewards) / len(rewards)
    return 1.0 if var > eps else 0.0
