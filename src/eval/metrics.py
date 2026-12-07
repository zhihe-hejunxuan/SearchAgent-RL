"""Task and agent-behavior metrics."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List

from src.reward.answer_reward import answer_reward, token_f1


def aggregate_qa_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    if not records:
        return {"n": 0, "em": 0.0, "f1": 0.0}
    ems = [answer_reward(r.get("prediction", ""), r.get("ground_truth")) for r in records]
    f1s = [token_f1(r.get("prediction", ""), r.get("ground_truth")) for r in records]
    return {
        "n": float(len(records)),
        "em": sum(ems) / len(ems),
        "f1": sum(f1s) / len(f1s),
    }


def aggregate_agent_metrics(records: List[Dict[str, Any]]) -> Dict[str, float]:
    if not records:
        return {}
    turns = [float(r.get("search_turns", 0)) for r in records]
    valid = [float(r.get("valid_action_rate", 1.0)) for r in records]
    repeated = [float(r.get("repeated_search_rate", 0.0)) for r in records]
    tokens = [float(r.get("generated_tokens", 0)) for r in records]
    return {
        "avg_search_turns": sum(turns) / len(turns),
        "valid_action_rate": sum(valid) / len(valid),
        "repeated_search_rate": sum(repeated) / len(repeated),
        "avg_generated_tokens": sum(tokens) / len(tokens),
    }


def reward_group_stats(group_rewards: List[List[float]]) -> Dict[str, float]:
    flat = [r for g in group_rewards for r in g]
    if not flat:
        return {"mean_reward": 0.0, "reward_variance": 0.0, "effective_group_ratio": 0.0}
    mean = sum(flat) / len(flat)
    var = sum((x - mean) ** 2 for x in flat) / len(flat)
    effective = 0
    for g in group_rewards:
        if len(g) <= 1:
            continue
        gm = sum(g) / len(g)
        gv = sum((x - gm) ** 2 for x in g) / len(g)
        if gv > 1e-8:
            effective += 1
    return {
        "mean_reward": mean,
        "reward_variance": var,
        "effective_group_ratio": effective / max(len(group_rewards), 1),
        "n_groups": float(len(group_rewards)),
        "reward_hist": dict(Counter(round(x, 3) for x in flat)),
    }
