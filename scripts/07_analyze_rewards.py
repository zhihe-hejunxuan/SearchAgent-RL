#!/usr/bin/env python3
"""Analyze reward distribution / effective group ratio from baseline or rollout logs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.metrics import reward_group_stats
from src.reward.answer_reward import answer_reward


def load_rewards_from_records(path: Path) -> List[float]:
    rewards = []
    with path.open() as f:
        for line in f:
            rec = json.loads(line)
            if "em" in rec:
                rewards.append(float(rec["em"]))
            else:
                rewards.append(answer_reward(rec.get("prediction", ""), rec.get("ground_truth")))
    return rewards


def fake_groups(rewards: List[float], group_size: int) -> List[List[float]]:
    """Approximate group variance by chunking independent samples (Phase0 diagnostic)."""
    groups = []
    for i in range(0, len(rewards), group_size):
        chunk = rewards[i : i + group_size]
        if len(chunk) == group_size:
            groups.append(chunk)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", type=str, help="jsonl from baseline eval")
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--output", type=str, required=True)
    args = parser.parse_args()

    rewards = load_rewards_from_records(Path(args.records))
    groups = fake_groups(rewards, args.group_size)
    stats = reward_group_stats(groups)
    stats["n_rewards"] = len(rewards)
    stats["note"] = (
        "Effective group ratio here chunks independent baseline samples; "
        "real GRPO groups are multiple rollouts of the same question."
    )
    Path(args.output).write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
