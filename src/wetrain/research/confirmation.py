"""Compare a shortlisted training policy to a reference on paired validation runs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from math import isfinite
from statistics import mean
from typing import Any

from .utils import safe_float


def confirm_candidate(
    *,
    candidate: str,
    baseline: str,
    direction: str,
    seeds: Sequence[int],
    evaluate: Callable[[str, int], float],
    min_wins: int | None = None,
    min_improvement: float = 0.0,
) -> dict[str, Any]:
    """Confirm a candidate on fresh validation data before using an independent test set.

    The evaluator receives a policy ID and a seed and returns one validation metric.
    It must use identical data, initialization and budget for both policies in a pair.
    Positive gains always favor the candidate. Ties are not wins. By default a strict
    majority of pairs and a positive mean gain are required. A candidate equal to
    the baseline is returned without retraining. Evaluation failures propagate.
    """
    if not all(isinstance(name, str) and name.strip() for name in (candidate, baseline)):
        raise ValueError("candidate and baseline must be non-empty policy IDs")
    if direction not in {"min", "max"}:
        raise ValueError("direction must be min or max")
    paired_seeds = tuple(seeds)
    if not paired_seeds or any(type(s) is not int for s in paired_seeds) or len(set(paired_seeds)) != len(paired_seeds):
        raise ValueError("seeds must be distinct integers and non-empty")
    required = len(paired_seeds) // 2 + 1 if min_wins is None else min_wins
    if type(required) is not int or not 1 <= required <= len(paired_seeds):
        raise ValueError("min_wins must be between 1 and the number of seeds")
    threshold = safe_float(min_improvement)
    if threshold is None or threshold < 0:
        raise ValueError("min_improvement must be finite and non-negative")

    pairs = []
    if candidate != baseline:
        for seed in paired_seeds:
            reference = safe_float(evaluate(baseline, seed))
            if reference is None:
                raise ValueError(f"Invalid confirmation metric for {baseline!r} at seed {seed}")
            score = safe_float(evaluate(candidate, seed))
            if score is None:
                raise ValueError(f"Invalid confirmation metric for {candidate!r} at seed {seed}")
            gain = score - reference if direction == "max" else reference - score
            if not isfinite(gain):
                raise ValueError(f"Non-finite paired gain at seed {seed}")
            pairs.append(dict(seed=seed, candidate=score, baseline=reference, gain=gain))
    wins = sum(row["gain"] > 0 for row in pairs)
    mean_gain = mean(row["gain"] for row in pairs) if pairs else None
    passed = mean_gain is not None and mean_gain > 0 and mean_gain >= threshold and wins >= required
    return dict(
        candidate=candidate,
        baseline=baseline,
        direction=direction,
        seeds=list(paired_seeds),
        min_wins=required,
        min_improvement=threshold,
        pairs=pairs,
        wins=wins,
        mean_gain=mean_gain,
        selected=candidate if passed else baseline,
        reason="same_candidate" if not pairs else "confirmed" if passed else "insufficient_gain",
    )


def confirm_candidate_across_panels(
    *,
    candidate: str,
    baseline: str,
    direction: str,
    seeds: Sequence[int],
    panels: Sequence[str],
    evaluate: Callable[[str, int, str], float],
    min_wins: int | None = None,
    min_improvement: float = 0.0,
) -> dict[str, Any]:
    """Keep the incumbent unless the paired confirmation passes on every named panel.

    Panels identify validation populations or time periods. A seed may refer to
    one fitted model scored on all panels. Callers can cache the fit accordingly.
    """
    if isinstance(panels, (str, bytes)):
        raise ValueError("panels must be a sequence of panel names")
    names = tuple(panels)
    if not names or any(not isinstance(p, str) or not p.strip() for p in names) or len(set(names)) != len(names):
        raise ValueError("panels must contain distinct non-empty names")
    reports = {}
    for panel in names:

        def score_panel(policy: str, seed: int, name: str = panel) -> float:
            return evaluate(policy, seed, name)

        reports[panel] = confirm_candidate(
            candidate=candidate,
            baseline=baseline,
            direction=direction,
            seeds=seeds,
            evaluate=score_panel,
            min_wins=min_wins,
            min_improvement=min_improvement,
        )
    passed = all(r["selected"] == candidate for r in reports.values())
    return dict(
        candidate=candidate,
        baseline=baseline,
        selected=candidate if passed else baseline,
        reason="same_candidate" if candidate == baseline else "confirmed" if passed else "insufficient_panel_gain",
        panels=reports,
    )
