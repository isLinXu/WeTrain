"""Custom verifier interface for PyTRIO + WeTrain Async GRPO (GSM8K & MATH-500).

Replace or point ``--verifier /path/to/your_verifier.py`` to any Python file
exposing one of:
- ``verify(response: str, ground_truth: str, prompt: str = "", metadata: dict | None = None) -> float``
- ``grade_answer(response: str, ground_truth: str) -> float``
- ``compute_reward(response: str, ground_truth: str) -> float``

Supports nested-brace ``\\boxed{...}`` extraction (e.g. ``\\boxed{\\frac{\\pi}{2}}``),
lightweight LaTeX normalization, and numeric/fraction equivalence.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any


def extract_boxed(text: str) -> str | None:
    """Return the content of the last ``\\boxed{...}`` block, supporting nested braces."""
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    pos = start
    n = len(text)
    while pos < n and depth > 0:
        ch = text[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:pos].strip()
        pos += 1
    return None


def normalize_answer(text: str) -> str:
    """Normalize LaTeX and numeric formatting for GSM8K & MATH-500 grading."""
    s = text.strip()
    s = s.replace("$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\[,;:! ]", "", s)
    s = s.replace(",", "").strip().rstrip(".")
    s = re.sub(r"\s+", "", s)
    return s


def _try_parse_number(expr: str) -> float | None:
    """Parse plain numbers or simple ``\\frac{a}{b}`` expressions into float."""
    try:
        return float(expr)
    except ValueError:
        pass
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", expr)
    if m:
        sign = -1.0 if m.group(1) == "-" else 1.0
        num = int(m.group(2))
        den = int(m.group(3))
        if den != 0:
            return sign * float(Fraction(num, den))
    return None


def verify(
    response: str,
    ground_truth: str,
    prompt: str = "",
    metadata: dict[str, Any] | None = None,
) -> float:
    """Score a single rollout completion against ``ground_truth``."""
    del prompt, metadata
    answer = extract_boxed(response)
    if answer is None:
        return 0.0
    norm_pred = normalize_answer(answer)
    norm_gt = normalize_answer(ground_truth)
    if norm_pred == norm_gt:
        return 1.0
    num_pred = _try_parse_number(norm_pred)
    num_gt = _try_parse_number(norm_gt)
    if num_pred is not None and num_gt is not None and abs(num_pred - num_gt) < 1e-6:
        return 1.0
    return 0.0
