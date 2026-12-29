"""Stability test report data classes."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ..ops.readiness import ProductionReadinessReport


@dataclass(slots=True)
class SoakTestCheck:
    code: str
    passed: bool
    message: str
    context: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class WorkloadStepContext:
    step: int
    bridge: Any
    learning_rate: float | None


@dataclass(slots=True)
class SoakTestReport:
    name: str
    passed: bool
    steps_requested: int
    steps_completed: int
    status: str
    checks: list[SoakTestCheck]
    readiness: ProductionReadinessReport
    manifest_path: Path | None = None
    event_log: dict[str, Any] = field(default_factory=dict)
    memory_records: int = 0
    checkpoint_count: int = 0
    history_max_length: int = 0
    first_metric: float | None = None
    final_metric: float | None = None
    best_metric: float | None = None
    metric_improvement: float | None = None
    intervention_counts: dict[str, int] = field(default_factory=dict)
    goal: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "steps_requested": self.steps_requested,
            "steps_completed": self.steps_completed,
            "status": self.status,
            "checks": [check.to_dict() for check in self.checks],
            "readiness": self.readiness.to_dict(),
            "manifest_path": str(self.manifest_path) if self.manifest_path is not None else None,
            "event_log": dict(self.event_log),
            "memory_records": self.memory_records,
            "checkpoint_count": self.checkpoint_count,
            "history_max_length": self.history_max_length,
            "first_metric": self.first_metric,
            "final_metric": self.final_metric,
            "best_metric": self.best_metric,
            "metric_improvement": self.metric_improvement,
            "intervention_counts": dict(self.intervention_counts),
            "goal": dict(self.goal),
        }


@dataclass(slots=True)
class EffectivenessTrialReport:
    seed: int
    steps_budgeted: int
    baseline_steps: int | None
    agent_steps: int | None
    baseline_final_metric: float | None
    agent_final_metric: float | None
    absolute_improvement: float | None
    relative_improvement: float | None
    mutation_count: int
    baseline_status: str
    agent_status: str
    valid: bool
    exclusion_reason: str | None = None
    baseline_manifest_path: Path | None = None
    agent_manifest_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "steps_budgeted": self.steps_budgeted,
            "baseline_steps": self.baseline_steps,
            "agent_steps": self.agent_steps,
            "baseline_final_metric": self.baseline_final_metric,
            "agent_final_metric": self.agent_final_metric,
            "absolute_improvement": self.absolute_improvement,
            "relative_improvement": self.relative_improvement,
            "mutation_count": self.mutation_count,
            "baseline_status": self.baseline_status,
            "agent_status": self.agent_status,
            "valid": self.valid,
            "exclusion_reason": self.exclusion_reason,
            "baseline_manifest_path": str(self.baseline_manifest_path) if self.baseline_manifest_path is not None else None,
            "agent_manifest_path": str(self.agent_manifest_path) if self.agent_manifest_path is not None else None,
        }


@dataclass(slots=True)
class AgentEffectivenessReport:
    name: str
    passed: bool
    steps: int
    baseline_final_metric: float | None
    agent_final_metric: float | None
    absolute_improvement: float | None
    relative_improvement: float | None
    mutation_count: int
    checks: list[SoakTestCheck]
    baseline_status: str
    agent_status: str
    baseline_manifest_path: Path | None = None
    agent_manifest_path: Path | None = None
    seeds: list[int] = field(default_factory=list)
    trials: list[EffectivenessTrialReport] = field(default_factory=list)
    valid_trial_count: int = 0
    min_valid_seeds: int = 1
    positive_trial_count: int = 0
    relative_improvement_stddev: float | None = None
    relative_improvement_ci95: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "steps": self.steps,
            "baseline_final_metric": self.baseline_final_metric,
            "agent_final_metric": self.agent_final_metric,
            "absolute_improvement": self.absolute_improvement,
            "relative_improvement": self.relative_improvement,
            "mutation_count": self.mutation_count,
            "checks": [check.to_dict() for check in self.checks],
            "baseline_status": self.baseline_status,
            "agent_status": self.agent_status,
            "baseline_manifest_path": str(self.baseline_manifest_path) if self.baseline_manifest_path is not None else None,
            "agent_manifest_path": str(self.agent_manifest_path) if self.agent_manifest_path is not None else None,
            "seeds": list(self.seeds),
            "trials": [trial.to_dict() for trial in self.trials],
            "valid_trial_count": self.valid_trial_count,
            "min_valid_seeds": self.min_valid_seeds,
            "positive_trial_count": self.positive_trial_count,
            "relative_improvement_stddev": self.relative_improvement_stddev,
            "relative_improvement_ci95": list(self.relative_improvement_ci95)
            if self.relative_improvement_ci95 is not None
            else None,
        }


@dataclass(slots=True)
class ValidationSuiteReport:
    name: str
    passed: bool
    soak_reports: list[SoakTestReport]
    effectiveness: AgentEffectivenessReport
    checks: list[SoakTestCheck]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "soak_reports": [report.to_dict() for report in self.soak_reports],
            "effectiveness": self.effectiveness.to_dict(),
            "checks": [check.to_dict() for check in self.checks],
            "summary": {
                "soak_passed": sum(1 for report in self.soak_reports if report.passed),
                "soak_total": len(self.soak_reports),
                "effectiveness_passed": self.effectiveness.passed,
            },
        }
