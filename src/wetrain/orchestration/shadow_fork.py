"""Counterfactual Shadow Forking orchestrator for lookahead training decisions.

At critical decision points (e.g., loss plateau, KL warning, or regime switch),
``ShadowForkOrchestrator`` forks *K* candidate branches from the exact same
checkpoint anchor, runs each branch for a short lookahead horizon (concurrently
via ``run_async`` or sequentially via ``run``), filters out branches that violate
safety constraints (such as KL ceilings or non-finite losses), and promotes the
best feasible branch back to the main training trajectory.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from math import isfinite
from time import perf_counter
from typing import Any, Literal

from wetrain.memory import ExperimentMemory, MemoryRecord

ObjectiveMode = Literal["maximize", "minimize"]
ConstraintOp = Literal["<=", "<", ">=", ">"]


@dataclass(slots=True)
class ShadowBranchSpec:
    """Candidate branch configuration forked from a shared anchor."""

    name: str
    config: dict[str, Any]
    tags: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ShadowBranchResult:
    """Outcome of running one counterfactual shadow branch."""

    name: str
    config: dict[str, Any]
    metrics: dict[str, float]
    objective_value: float | None
    feasible: bool
    violation_reasons: list[str] = field(default_factory=list)
    checkpoint_path: str | None = None
    elapsed_seconds: float = 0.0
    error: str | None = None
    # Optional runtime handle (e.g., live PyTRIO TrainingClient) for zero-copy promotion.
    handle: Any = field(default=None, repr=False)


@dataclass(slots=True)
class ShadowForkDecision:
    """Structured selection decision across all forked shadow branches."""

    anchor_path: str
    objective_metric: str
    objective_mode: ObjectiveMode
    winner: ShadowBranchResult | None
    branches: list[ShadowBranchResult] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_path": self.anchor_path,
            "objective_metric": self.objective_metric,
            "objective_mode": self.objective_mode,
            "winner": self.winner.name if self.winner is not None else None,
            "winner_config": dict(self.winner.config) if self.winner is not None else None,
            "winner_metrics": dict(self.winner.metrics) if self.winner is not None else None,
            "summary": self.summary,
            "branches": [
                {
                    "name": b.name,
                    "config": dict(b.config),
                    "metrics": dict(b.metrics),
                    "objective_value": b.objective_value,
                    "feasible": b.feasible,
                    "violation_reasons": list(b.violation_reasons),
                    "checkpoint_path": b.checkpoint_path,
                    "elapsed_seconds": round(b.elapsed_seconds, 3),
                    "error": b.error,
                }
                for b in self.branches
            ],
        }


def _check_constraint(value: float, op: ConstraintOp, limit: float) -> bool:
    if op == "<=":
        return value <= limit
    if op == "<":
        return value < limit
    if op == ">=":
        return value >= limit
    if op == ">":
        return value > limit
    raise ValueError(f"Unsupported constraint operator: {op!r}")


class ShadowForkOrchestrator:
    """Evaluates counterfactual lookahead branches from a shared checkpoint anchor."""

    def __init__(
        self,
        *,
        objective_metric: str,
        objective_mode: ObjectiveMode = "maximize",
        constraints: Mapping[str, tuple[ConstraintOp, float]] | None = None,
        reject_non_finite: bool = True,
        branch_timeout_seconds: float | None = None,
        memory: ExperimentMemory | None = None,
    ) -> None:
        if objective_mode not in ("maximize", "minimize"):
            raise ValueError("objective_mode must be 'maximize' or 'minimize'")
        if branch_timeout_seconds is not None and branch_timeout_seconds <= 0.0:
            raise ValueError("branch_timeout_seconds must be > 0 or None")
        self.objective_metric = objective_metric
        self.objective_mode: ObjectiveMode = objective_mode
        self.constraints: dict[str, tuple[ConstraintOp, float]] = dict(constraints or {})
        self.reject_non_finite = reject_non_finite
        self.branch_timeout_seconds = branch_timeout_seconds
        self.memory = memory

    @staticmethod
    def _validate_branches(branches: Sequence[ShadowBranchSpec]) -> None:
        if not branches:
            raise ValueError("ShadowForkOrchestrator requires at least one branch spec")
        seen: set[str] = set()
        for spec in branches:
            if spec.name in seen:
                raise ValueError(f"Duplicate shadow branch name: {spec.name!r}")
            seen.add(spec.name)

    def _evaluate_outcome(
        self,
        spec: ShadowBranchSpec,
        raw_result: Mapping[str, Any],
        elapsed_seconds: float,
    ) -> ShadowBranchResult:
        raw_metrics = raw_result.get("metrics", raw_result)
        metrics: dict[str, float] = {}
        violations: list[str] = []

        if isinstance(raw_metrics, Mapping):
            for k, v in raw_metrics.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    val = float(v)
                    if self.reject_non_finite and not isfinite(val):
                        violations.append(f"non_finite:{k}")
                    else:
                        metrics[str(k)] = val

        for metric_key, (op, limit) in self.constraints.items():
            if metric_key not in metrics:
                violations.append(f"missing_constraint_metric:{metric_key}")
            elif not _check_constraint(metrics[metric_key], op, limit):
                violations.append(
                    f"constraint_violated:{metric_key}={metrics[metric_key]:.4f}!({op}{limit:.4f})"
                )

        obj_val = metrics.get(self.objective_metric)
        if obj_val is None or not isfinite(obj_val):
            violations.append(f"missing_objective:{self.objective_metric}")

        feasible = len(violations) == 0
        ckpt_raw = raw_result.get("checkpoint_path")
        ckpt_path = str(ckpt_raw) if ckpt_raw is not None else None
        return ShadowBranchResult(
            name=spec.name,
            config=dict(spec.config),
            metrics=metrics,
            objective_value=obj_val,
            feasible=feasible,
            violation_reasons=violations,
            checkpoint_path=ckpt_path,
            elapsed_seconds=elapsed_seconds,
            handle=raw_result.get("handle"),
        )

    def _select_winner(
        self,
        *,
        anchor_path: str,
        results: list[ShadowBranchResult],
    ) -> ShadowForkDecision:
        feasible = [r for r in results if r.feasible and r.objective_value is not None]
        winner: ShadowBranchResult | None = None
        if feasible:
            if self.objective_mode == "maximize":
                winner = max(feasible, key=lambda r: float(r.objective_value or 0.0))
            else:
                winner = min(feasible, key=lambda r: float(r.objective_value or 0.0))

        if winner is not None:
            summary = (
                f"Promoted branch '{winner.name}' "
                f"({self.objective_metric}={winner.objective_value:.4f}) "
                f"out of {len(feasible)}/{len(results)} feasible branches."
            )
        else:
            summary = (
                f"No feasible shadow branch out of {len(results)}; "
                f"keep anchor '{anchor_path}'."
            )

        if self.memory is not None:
            for idx, branch in enumerate(results, start=1):
                self.memory.append(
                    MemoryRecord(
                        experiment=f"shadow-fork:{branch.name}",
                        step=idx,
                        metrics=dict(branch.metrics),
                        optimization={
                            "learning_rate": float(branch.config.get("lr", branch.config.get("learning_rate", 0.0)))
                            if isinstance(branch.config.get("lr", branch.config.get("learning_rate", 0.0)), (int, float))
                            else 0.0,
                        },
                        representation={},
                        runtime={"elapsed_seconds": branch.elapsed_seconds},
                        data={},
                        diagnostics={
                            "anchor_path": anchor_path,
                            "config": dict(branch.config),
                            "feasible": branch.feasible,
                            "violation_reasons": list(branch.violation_reasons),
                            "winner": branch is winner,
                        },
                        graph={},
                        tags={
                            "source": "shadow_fork",
                            "branch": branch.name,
                            "winner": branch is winner,
                            "feasible": branch.feasible,
                        },
                    )
                )
            self.memory.flush()

        return ShadowForkDecision(
            anchor_path=anchor_path,
            objective_metric=self.objective_metric,
            objective_mode=self.objective_mode,
            winner=winner,
            branches=results,
            summary=summary,
        )

    def run(
        self,
        *,
        anchor_path: str,
        branches: Sequence[ShadowBranchSpec],
        branch_runner: Callable[[str, ShadowBranchSpec], Mapping[str, Any]],
    ) -> ShadowForkDecision:
        """Execute all shadow branches sequentially and return the promotion decision."""
        self._validate_branches(branches)
        results: list[ShadowBranchResult] = []
        for spec in branches:
            t0 = perf_counter()
            try:
                raw = branch_runner(anchor_path, spec)
                results.append(self._evaluate_outcome(spec, raw, perf_counter() - t0))
            except Exception as exc:
                results.append(
                    ShadowBranchResult(
                        name=spec.name,
                        config=dict(spec.config),
                        metrics={},
                        objective_value=None,
                        feasible=False,
                        violation_reasons=[f"exception:{type(exc).__name__}"],
                        elapsed_seconds=perf_counter() - t0,
                        error=str(exc),
                    )
                )
        return self._select_winner(anchor_path=anchor_path, results=results)

    async def run_async(
        self,
        *,
        anchor_path: str,
        branches: Sequence[ShadowBranchSpec],
        branch_runner: Callable[[str, ShadowBranchSpec], Awaitable[Mapping[str, Any]]],
    ) -> ShadowForkDecision:
        """Execute all shadow branches concurrently via ``asyncio.gather``."""
        self._validate_branches(branches)

        async def _eval_one(spec: ShadowBranchSpec) -> ShadowBranchResult:
            t0 = perf_counter()
            try:
                coro = branch_runner(anchor_path, spec)
                if self.branch_timeout_seconds is not None:
                    raw = await asyncio.wait_for(coro, timeout=self.branch_timeout_seconds)
                else:
                    raw = await coro
                return self._evaluate_outcome(spec, raw, perf_counter() - t0)
            except asyncio.TimeoutError:
                return ShadowBranchResult(
                    name=spec.name,
                    config=dict(spec.config),
                    metrics={},
                    objective_value=None,
                    feasible=False,
                    violation_reasons=[f"timeout:{self.branch_timeout_seconds}s"],
                    elapsed_seconds=perf_counter() - t0,
                    error=f"Branch timed out after {self.branch_timeout_seconds}s",
                )
            except Exception as exc:
                return ShadowBranchResult(
                    name=spec.name,
                    config=dict(spec.config),
                    metrics={},
                    objective_value=None,
                    feasible=False,
                    violation_reasons=[f"exception:{type(exc).__name__}"],
                    elapsed_seconds=perf_counter() - t0,
                    error=str(exc),
                )

        results = list(await asyncio.gather(*(_eval_one(spec) for spec in branches)))
        return self._select_winner(anchor_path=anchor_path, results=results)
