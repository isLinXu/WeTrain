"""Primal-Dual Lagrangian adaptive control & Pareto Frontier selection.

Addresses multi-objective tension in LLM post-training / RLVR (maximizing reward
or preference margin while controlling KL drift, response length / overthinking,
and compute cost):

1. ``PrimalDualController`` updates nonnegative Lagrange multipliers online via
   projected subgradient ascent: ``lambda_t = clip(lambda_{t-1} + lr * (val - limit))``,
   replacing static hand-tuned penalty coefficients (e.g., ``kl_coef``, ``len_coef``).
2. ``ParetoFrontierSelector`` extracts the non-dominated Pareto front across
   candidate branches/trials and selects a recommended winner under configurable
   preference weights (``quality_first``, ``balanced``, ``cost_first``, or custom).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Literal

Direction = Literal["maximize", "minimize"]


@dataclass(slots=True)
class DualConstraint:
    """Upper-bound constraint ``metric <= target_limit`` governed by a Lagrange multiplier."""

    name: str
    metric: str
    target_limit: float
    dual_lr: float = 0.05
    initial_lambda: float = 0.05
    min_lambda: float = 0.0
    max_lambda: float = 5.0
    normalize_by_limit: bool = True

    def __post_init__(self) -> None:
        if self.dual_lr <= 0.0:
            raise ValueError("DualConstraint.dual_lr must be > 0")
        if self.min_lambda < 0.0 or self.max_lambda < self.min_lambda:
            raise ValueError("Invalid DualConstraint lambda bounds")


@dataclass(slots=True)
class DualUpdateSummary:
    """Snapshot after one primal-dual multiplier update step."""

    multipliers: dict[str, float]
    violations: dict[str, float]
    total_penalty: float


class PrimalDualController:
    """Online projected subgradient controller for multi-constraint RL/DPO penalties."""

    def __init__(self, constraints: Sequence[DualConstraint]) -> None:
        if not constraints:
            raise ValueError("PrimalDualController requires at least one DualConstraint")
        seen: set[str] = set()
        for c in constraints:
            if c.name in seen:
                raise ValueError(f"Duplicate DualConstraint name: {c.name!r}")
            seen.add(c.name)
        self._constraints: dict[str, DualConstraint] = {c.name: c for c in constraints}
        self._lambdas: dict[str, float] = {
            c.name: max(c.min_lambda, min(c.max_lambda, float(c.initial_lambda)))
            for c in constraints
        }
        self._steps: int = 0

    @property
    def multipliers(self) -> dict[str, float]:
        return dict(self._lambdas)

    def update(self, metrics: Mapping[str, Any]) -> DualUpdateSummary:
        """Update multipliers from observed step metrics and return total Lagrangian penalty."""
        violations: dict[str, float] = {}
        total_penalty = 0.0
        for name, spec in self._constraints.items():
            raw = metrics.get(spec.metric)
            if not isinstance(raw, (int, float)) or isinstance(raw, bool):
                continue
            val = float(raw)
            if not isfinite(val):
                continue
            raw_viol = val - spec.target_limit
            if spec.normalize_by_limit and abs(spec.target_limit) > 1e-8:
                scaled_viol = raw_viol / abs(spec.target_limit)
            else:
                scaled_viol = raw_viol
            new_lam = self._lambdas[name] + spec.dual_lr * scaled_viol
            new_lam = max(spec.min_lambda, min(spec.max_lambda, new_lam))
            self._lambdas[name] = new_lam
            violations[name] = raw_viol
            total_penalty += new_lam * max(0.0, raw_viol)
        self._steps += 1
        return DualUpdateSummary(
            multipliers=dict(self._lambdas),
            violations=violations,
            total_penalty=total_penalty,
        )

    def state_dict(self) -> dict[str, Any]:
        return {"steps": self._steps, "lambdas": dict(self._lambdas)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._steps = int(state.get("steps", 0))
        raw_lams = state.get("lambdas", {})
        if isinstance(raw_lams, Mapping):
            for name, spec in self._constraints.items():
                if name in raw_lams:
                    val = float(raw_lams[name])
                    self._lambdas[name] = max(spec.min_lambda, min(spec.max_lambda, val))


@dataclass(slots=True)
class ParetoCandidate:
    """Candidate solution evaluated on multiple objectives."""

    name: str
    metrics: dict[str, float]
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParetoSelectionResult:
    """Non-dominated Pareto front plus weighted recommendation."""

    pareto_front: list[ParetoCandidate]
    dominated: list[ParetoCandidate]
    recommended: ParetoCandidate | None
    scores: dict[str, float] = field(default_factory=dict)


class ParetoFrontierSelector:
    """Extracts the exact non-dominated Pareto frontier and ranks solutions."""

    def __init__(self, objectives: Mapping[str, Direction]) -> None:
        if not objectives:
            raise ValueError("ParetoFrontierSelector requires at least one objective")
        for key, direction in objectives.items():
            if direction not in ("maximize", "minimize"):
                raise ValueError(f"Objective {key!r} direction must be 'maximize' or 'minimize'")
        self.objectives: dict[str, Direction] = dict(objectives)

    def _dominates(self, a: ParetoCandidate, b: ParetoCandidate) -> bool:
        """Return True iff candidate ``a`` Pareto-dominates ``b``."""
        strictly_better = False
        for metric, direction in self.objectives.items():
            va = a.metrics[metric]
            vb = b.metrics[metric]
            if direction == "maximize":
                if va < vb:
                    return False
                if va > vb:
                    strictly_better = True
            else:
                if va > vb:
                    return False
                if va < vb:
                    strictly_better = True
        return strictly_better

    def select(
        self,
        candidates: Sequence[ParetoCandidate],
        *,
        weights: Mapping[str, float] | None = None,
    ) -> ParetoSelectionResult:
        """Compute Pareto front and pick recommended candidate by normalized weighted utility."""
        valid = [
            c
            for c in candidates
            if all(
                k in c.metrics and isfinite(c.metrics[k])
                for k in self.objectives
            )
        ]
        if not valid:
            return ParetoSelectionResult(pareto_front=[], dominated=[], recommended=None)

        front: list[ParetoCandidate] = []
        dominated: list[ParetoCandidate] = []
        for idx, cand in enumerate(valid):
            is_dom = any(
                self._dominates(other, cand)
                for j, other in enumerate(valid)
                if j != idx
            )
            if is_dom:
                dominated.append(cand)
            else:
                front.append(cand)

        # Min-max normalize objectives across the Pareto front for scale-free ranking.
        resolved_weights = {
            k: float(weights.get(k, 1.0)) if weights is not None else 1.0
            for k in self.objectives
        }
        weight_sum = sum(abs(w) for w in resolved_weights.values()) or 1.0
        norm_weights = {k: w / weight_sum for k, w in resolved_weights.items()}

        mins = {k: min(c.metrics[k] for c in front) for k in self.objectives}
        maxs = {k: max(c.metrics[k] for c in front) for k in self.objectives}

        scores: dict[str, float] = {}
        for cand in front:
            utility = 0.0
            for metric, direction in self.objectives.items():
                lo, hi = mins[metric], maxs[metric]
                if hi - lo < 1e-12:
                    norm_val = 1.0
                elif direction == "maximize":
                    norm_val = (cand.metrics[metric] - lo) / (hi - lo)
                else:
                    norm_val = (hi - cand.metrics[metric]) / (hi - lo)
                utility += norm_weights[metric] * norm_val
            scores[cand.name] = utility

        recommended = max(front, key=lambda c: scores[c.name])
        return ParetoSelectionResult(
            pareto_front=front,
            dominated=dominated,
            recommended=recommended,
            scores=scores,
        )


__all__ = [
    "DualConstraint",
    "DualUpdateSummary",
    "ParetoCandidate",
    "ParetoFrontierSelector",
    "ParetoSelectionResult",
    "PrimalDualController",
]
