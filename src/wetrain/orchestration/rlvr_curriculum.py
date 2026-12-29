"""Difficulty-aware RLVR curriculum and dynamic rollout budget controller.

Targets a major compute bottleneck observed in live GRPO / DAPO / ReTool runs:
when most prompts in a batch are either always solved (pass rate ~1.0) or never
solved (pass rate ~0.0), 50%–87.5% of groups become degenerate (zero advantage)
and waste remote sampling tokens.

This controller maintains a lightweight online Beta-Binomial posterior
``Beta(alpha_i, beta_i)`` per problem ID and:
1. Prioritizes prompts near the high-information "golden learning zone"
   (maximizing Bernoulli variance ``p_i * (1 - p_i)`` plus an exploration bonus).
2. Dynamically allocates ``group_size`` (more trajectories for golden-zone
   prompts, fewer for saturated easy/hard prompts) to raise effective gradient
   token utilization without modifying the underlying RL loss.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class ProblemDifficultyState:
    """Online Beta-Binomial difficulty tracker for one prompt/task ID."""

    problem_id: str
    alpha: float = 1.0
    beta: float = 1.0
    attempts: int = 0
    total_trajectories: int = 0
    degenerate_hits: int = 0

    @property
    def pass_rate(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance_score(self) -> float:
        """Bernoulli variance ``p * (1 - p)`` peaking at 0.25 when ``p = 0.5``."""
        p = self.pass_rate
        return p * (1.0 - p)

    @property
    def in_golden_zone(self) -> bool:
        p = self.pass_rate
        return 0.2 <= p <= 0.8


@dataclass(slots=True)
class RolloutPlan:
    """Per-prompt rollout scheduling decision emitted by :class:`RLVRCurriculumController`."""

    problem_id: str
    group_size: int
    estimated_pass_rate: float
    priority_score: float
    in_golden_zone: bool


class RLVRCurriculumController:
    """Online Bayesian curriculum & dynamic ``group_size`` router for RLVR / Agentic RL."""

    def __init__(
        self,
        *,
        min_group_size: int = 4,
        max_group_size: int = 8,
        exploration_bonus: float = 0.15,
        golden_low: float = 0.2,
        golden_high: float = 0.8,
        decay: float = 0.95,
    ) -> None:
        if min_group_size < 2:
            raise ValueError("min_group_size must be >= 2 for group-relative advantages")
        if max_group_size < min_group_size:
            raise ValueError("max_group_size must be >= min_group_size")
        if not (0.0 < golden_low < golden_high < 1.0):
            raise ValueError("golden_low/golden_high must satisfy 0 < golden_low < golden_high < 1")
        if not (0.0 < decay <= 1.0):
            raise ValueError("decay must be in (0, 1]")

        self.min_group_size = min_group_size
        self.max_group_size = max_group_size
        self.exploration_bonus = exploration_bonus
        self.golden_low = golden_low
        self.golden_high = golden_high
        self.decay = decay
        self._states: dict[str, ProblemDifficultyState] = {}
        self._total_updates: int = 0
        self._total_degenerate_updates: int = 0

    def _get_state(self, problem_id: str) -> ProblemDifficultyState:
        st = self._states.get(problem_id)
        if st is None:
            st = ProblemDifficultyState(problem_id=problem_id)
            self._states[problem_id] = st
        return st

    def score_problem(self, problem_id: str) -> float:
        """Compute information-gain priority: ``p(1-p) + exploration_bonus / sqrt(attempts + 1)``."""
        st = self._get_state(problem_id)
        explore = self.exploration_bonus / math.sqrt(st.attempts + 1.0)
        return st.variance_score + explore

    def allocate_group_size(self, problem_id: str) -> int:
        """Assign larger ``group_size`` in the golden zone and shrink for saturated prompts."""
        st = self._get_state(problem_id)
        if st.attempts == 0:
            return self.max_group_size
        p = st.pass_rate
        if self.golden_low <= p <= self.golden_high:
            return self.max_group_size
        return self.min_group_size

    def select_batch(self, problem_ids: Sequence[str], *, batch_size: int) -> list[RolloutPlan]:
        """Rank candidate problems by learning value and return top-``batch_size`` rollout plans."""
        if batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        unique_ids = list(dict.fromkeys(problem_ids))
        scored: list[RolloutPlan] = []
        for pid in unique_ids:
            st = self._get_state(pid)
            p = st.pass_rate
            scored.append(
                RolloutPlan(
                    problem_id=pid,
                    group_size=self.allocate_group_size(pid),
                    estimated_pass_rate=p,
                    priority_score=self.score_problem(pid),
                    in_golden_zone=(self.golden_low <= p <= self.golden_high),
                )
            )
        scored.sort(key=lambda plan: plan.priority_score, reverse=True)
        return scored[: min(batch_size, len(scored))]

    def update(self, problem_id: str, *, correct_count: int, total_count: int) -> ProblemDifficultyState:
        """Update online Beta posterior after a group rollout finishes."""
        if total_count <= 0:
            raise ValueError("total_count must be > 0")
        if correct_count < 0 or correct_count > total_count:
            raise ValueError("correct_count must be in [0, total_count]")
        st = self._get_state(problem_id)
        # Apply gentle exponential forgetting so improving student models can shift difficulty.
        st.alpha = 1.0 + (st.alpha - 1.0) * self.decay + float(correct_count)
        st.beta = 1.0 + (st.beta - 1.0) * self.decay + float(total_count - correct_count)
        st.attempts += 1
        st.total_trajectories += total_count
        self._total_updates += 1
        if correct_count == 0 or correct_count == total_count:
            st.degenerate_hits += 1
            self._total_degenerate_updates += 1
        return st

    def state_dict(self) -> dict[str, Any]:
        """Serialize Beta posteriors and counters for checkpoint persistence."""
        return {
            "total_updates": self._total_updates,
            "total_degenerate_updates": self._total_degenerate_updates,
            "problems": {
                pid: {
                    "alpha": st.alpha,
                    "beta": st.beta,
                    "attempts": st.attempts,
                    "total_trajectories": st.total_trajectories,
                    "degenerate_hits": st.degenerate_hits,
                }
                for pid, st in self._states.items()
            },
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore Beta posteriors and counters from a saved checkpoint."""
        self._total_updates = int(state.get("total_updates", 0))
        self._total_degenerate_updates = int(state.get("total_degenerate_updates", 0))
        self._states.clear()
        raw_problems = state.get("problems", {})
        if isinstance(raw_problems, dict):
            for pid, data in raw_problems.items():
                if not isinstance(data, dict):
                    continue
                self._states[str(pid)] = ProblemDifficultyState(
                    problem_id=str(pid),
                    alpha=float(data.get("alpha", 1.0)),
                    beta=float(data.get("beta", 1.0)),
                    attempts=int(data.get("attempts", 0)),
                    total_trajectories=int(data.get("total_trajectories", 0)),
                    degenerate_hits=int(data.get("degenerate_hits", 0)),
                )

    def summary(self) -> dict[str, Any]:
        states = list(self._states.values())
        n = len(states)
        golden = sum(1 for s in states if self.golden_low <= s.pass_rate <= self.golden_high)
        return {
            "tracked_problems": n,
            "golden_zone_count": golden,
            "golden_zone_fraction": round(golden / n, 4) if n > 0 else 0.0,
            "mean_estimated_pass_rate": round(sum(s.pass_rate for s in states) / n, 4) if n > 0 else 0.5,
            "total_updates": self._total_updates,
            "degenerate_update_rate": (
                round(self._total_degenerate_updates / self._total_updates, 4)
                if self._total_updates > 0
                else 0.0
            ),
        }


__all__ = [
    "ProblemDifficultyState",
    "RLVRCurriculumController",
    "RolloutPlan",
]
