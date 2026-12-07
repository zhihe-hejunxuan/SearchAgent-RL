"""Answer normalization shared by reward and evaluation."""

from __future__ import annotations

import re
import string
from typing import Iterable, List, Union


def normalize_answer(text: str) -> str:
    if text is None:
        return ""
    text = str(text).lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())
    return text


def extract_answer(text: str) -> str:
    """Prefer content inside <answer>...</answer>; fallback to full text."""
    if text is None:
        return ""
    match = re.search(r"<answer>(.*?)</answer>", str(text), flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return str(text).strip()


def as_answer_list(ground_truth: Union[str, Iterable[str], dict]) -> List[str]:
    if ground_truth is None:
        return []
    if isinstance(ground_truth, dict):
        # Search-R1 style: {"target": [...]} or {"ground_truth": ...}
        for key in ("target", "ground_truth", "answer", "answers"):
            if key in ground_truth:
                return as_answer_list(ground_truth[key])
        return [str(ground_truth)]
    if isinstance(ground_truth, str):
        return [ground_truth]
    return [str(x) for x in ground_truth]
