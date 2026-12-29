"""Paired, same-budget Agent effectiveness comparisons for stability validation."""

from __future__ import annotations

import random
from collections.abc import Iterable
from statistics import fmean, stdev
from typing import Any

from ..agents import AdaptiveLRAgent, MemoryAgent, ReportAgent
from ..core.experiment import Experiment
from ..governance import InterventionPolicy
from .config import EffectivenessConfig
from .helpers import manifest_path, safe_float
from .reports import AgentEffectivenessReport, EffectivenessTrialReport, SoakTestCheck

_TERMINAL_STATUSES = {"goal_reached", "max_steps_reached"}
_T_975 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def run_adaptive_lr_effectiveness_check(config: EffectivenessConfig | None = None) -> AgentEffectivenessReport:
    """Compare a governed AdaptiveLRAgent with a baseline over paired seeds.

    Each seed supplies the same synthetic workload realization to both arms.
    Both arms receive the same configured step budget; incomplete or non-finite
    pairs are retained in the report but never contribute to summary metrics.
    This synthetic check validates the harness and policy path, not model-quality
    gains on real training workloads.
    """

    config = config or EffectivenessConfig()
    trials = [_run_paired_trial(config, seed) for seed in config.seeds]
    valid_trials = [trial for trial in trials if trial.valid]
    relative_values = [trial.relative_improvement for trial in valid_trials]
    absolute_values = [trial.absolute_improvement for trial in valid_trials]
    baseline_values = [trial.baseline_final_metric for trial in valid_trials]
    agent_values = [trial.agent_final_metric for trial in valid_trials]

    relative_improvement = _mean(relative_values)
    absolute_improvement = _mean(absolute_values)
    baseline_final = _mean(baseline_values)
    agent_final = _mean(agent_values)
    relative_stddev, relative_ci95 = _mean_confidence_interval(relative_values)
    mutation_count = sum(trial.mutation_count for trial in trials)
    positive_trial_count = sum(1 for value in relative_values if value is not None and value > 0.0)

    baseline_completed = all(
        trial.baseline_status in _TERMINAL_STATUSES and trial.baseline_steps == config.steps for trial in trials
    )
    agent_completed = all(
        trial.agent_status in _TERMINAL_STATUSES and trial.agent_steps == config.steps for trial in trials
    )
    budgets_equal = all(
        trial.baseline_steps == trial.steps_budgeted == trial.agent_steps for trial in trials
    )
    enough_valid_trials = len(valid_trials) >= config.min_valid_seeds
    every_valid_trial_mutated = bool(valid_trials) and all(trial.mutation_count > 0 for trial in valid_trials)
    interval_supports_improvement = relative_ci95 is not None and relative_ci95[0] > 0.0

    checks = [
        SoakTestCheck(
            code="baseline_completed",
            passed=baseline_completed,
            message="Every baseline trial completed the requested step budget.",
            context={
                "completed": sum(
                    1 for trial in trials
                    if trial.baseline_status in _TERMINAL_STATUSES and trial.baseline_steps == config.steps
                ),
                "total": len(trials),
            },
        ),
        SoakTestCheck(
            code="agent_completed",
            passed=agent_completed,
            message="Every Agent trial completed the requested step budget.",
            context={
                "completed": sum(
                    1 for trial in trials
                    if trial.agent_status in _TERMINAL_STATUSES and trial.agent_steps == config.steps
                ),
                "total": len(trials),
            },
        ),
        SoakTestCheck(
            code="paired_budget_equal",
            passed=budgets_equal,
            message="Baseline and Agent arms used the same requested step budget for every seed.",
            context={"steps": config.steps, "seeds": list(config.seeds)},
        ),
        SoakTestCheck(
            code="enough_valid_trials",
            passed=enough_valid_trials,
            message="Enough finite, completed paired trials remain for the configured comparison.",
            context={"valid": len(valid_trials), "minimum": config.min_valid_seeds, "requested": len(trials)},
        ),
        SoakTestCheck(
            code="agent_mutated_learning_rate",
            passed=every_valid_trial_mutated,
            message="Every valid Agent trial executed at least one governed learning-rate mutation.",
            context={
                "mutation_count": mutation_count,
                "mutated_valid_trials": sum(1 for trial in valid_trials if trial.mutation_count > 0),
                "valid_trials": len(valid_trials),
            },
        ),
        SoakTestCheck(
            code="agent_improved_final_metric",
            passed=bool(
                enough_valid_trials
                and relative_improvement is not None
                and relative_improvement >= config.min_relative_improvement
                and interval_supports_improvement
            ),
            message="Mean paired improvement meets the threshold and its 95% interval excludes no improvement.",
            context={
                "mean_relative_improvement": relative_improvement,
                "relative_improvement_stddev": relative_stddev,
                "relative_improvement_ci95": list(relative_ci95) if relative_ci95 is not None else None,
                "positive_trials": positive_trial_count,
                "minimum": config.min_relative_improvement,
                "confidence_interval_excludes_zero": interval_supports_improvement,
            },
        ),
    ]

    return AgentEffectivenessReport(
        name=config.name,
        passed=all(check.passed for check in checks),
        steps=config.steps,
        baseline_final_metric=baseline_final,
        agent_final_metric=agent_final,
        absolute_improvement=absolute_improvement,
        relative_improvement=relative_improvement,
        mutation_count=mutation_count,
        checks=checks,
        baseline_status=_common_status(trial.baseline_status for trial in trials),
        agent_status=_common_status(trial.agent_status for trial in trials),
        baseline_manifest_path=next((trial.baseline_manifest_path for trial in trials if trial.baseline_manifest_path), None),
        agent_manifest_path=next((trial.agent_manifest_path for trial in trials if trial.agent_manifest_path), None),
        seeds=list(config.seeds),
        trials=trials,
        valid_trial_count=len(valid_trials),
        min_valid_seeds=config.min_valid_seeds,
        positive_trial_count=positive_trial_count,
        relative_improvement_stddev=relative_stddev,
        relative_improvement_ci95=relative_ci95,
    )


def _run_paired_trial(config: EffectivenessConfig, seed: int) -> EffectivenessTrialReport:
    target_learning_rate, noise = _seed_workload(config, seed)
    baseline_bridge = None
    baseline_result = None
    agent_bridge = None
    agent_result = None
    baseline_error: str | None = None
    agent_error: str | None = None

    try:
        baseline_bridge, baseline_result = _run_lr_sensitivity_trial(
            config,
            name=f"{config.name}-seed-{seed}-baseline",
            use_agent=False,
            target_learning_rate=target_learning_rate,
            noise=noise,
        )
    except Exception as exc:  # Keep failed seeds visible while allowing other pairs to run.
        baseline_error = f"{type(exc).__name__}: {exc}"[:500]

    if baseline_error is None:
        try:
            agent_bridge, agent_result = _run_lr_sensitivity_trial(
                config,
                name=f"{config.name}-seed-{seed}-agent",
                use_agent=True,
                target_learning_rate=target_learning_rate,
                noise=noise,
            )
        except Exception as exc:  # Keep failed seeds visible while allowing other pairs to run.
            agent_error = f"{type(exc).__name__}: {exc}"[:500]
    else:
        agent_error = "not run because the paired baseline failed"

    baseline_status = baseline_result.state.status if baseline_result is not None else "failed"
    agent_status = agent_result.state.status if agent_result is not None else "failed"
    baseline_steps = baseline_result.state.step if baseline_result is not None else None
    agent_steps = agent_result.state.step if agent_result is not None else None
    baseline_metric = safe_float(baseline_result.state.metric("loss")) if baseline_result is not None else None
    agent_metric = safe_float(agent_result.state.metric("loss")) if agent_result is not None else None
    mutation_count = 0
    if agent_bridge is not None:
        mutation_count = int(agent_bridge.intervention_tracker.to_dict()["counts"].get("adjust_learning_rate", 0))

    reasons = []
    if baseline_error:
        reasons.append(f"baseline failed: {baseline_error}")
    if agent_error:
        reasons.append(f"Agent failed: {agent_error}")
    if baseline_error is None and (baseline_status not in _TERMINAL_STATUSES or baseline_steps != config.steps):
        reasons.append("baseline did not complete the requested step budget")
    if agent_error is None and (agent_status not in _TERMINAL_STATUSES or agent_steps != config.steps):
        reasons.append("Agent did not complete the requested step budget")
    if baseline_metric is None:
        reasons.append("baseline final metric is missing or non-finite")
    if agent_metric is None:
        reasons.append("Agent final metric is missing or non-finite")
    if baseline_steps != agent_steps:
        reasons.append("baseline and Agent consumed different step budgets")

    absolute_improvement = None
    relative_improvement = None
    if not reasons and baseline_metric is not None and agent_metric is not None:
        absolute_improvement = safe_float(baseline_metric - agent_metric)
        if absolute_improvement is not None and baseline_metric != 0.0:
            relative_improvement = safe_float(absolute_improvement / abs(baseline_metric))
        if absolute_improvement is None or relative_improvement is None:
            reasons.append("relative improvement is missing or non-finite")
            absolute_improvement = None

    valid = not reasons

    return EffectivenessTrialReport(
        seed=seed,
        steps_budgeted=config.steps,
        baseline_steps=baseline_steps,
        agent_steps=agent_steps,
        baseline_final_metric=baseline_metric,
        agent_final_metric=agent_metric,
        absolute_improvement=absolute_improvement,
        relative_improvement=relative_improvement,
        mutation_count=mutation_count,
        baseline_status=baseline_status,
        agent_status=agent_status,
        valid=valid,
        exclusion_reason="; ".join(reasons) if reasons else None,
        baseline_manifest_path=manifest_path(baseline_result.graph.snapshot()) if baseline_result is not None else None,
        agent_manifest_path=manifest_path(agent_result.graph.snapshot()) if agent_result is not None else None,
    )


def _seed_workload(config: EffectivenessConfig, seed: int) -> tuple[float, tuple[float, ...]]:
    """Create a reproducible per-seed optimum and common random metric noise."""

    rng = random.Random(seed)
    target_learning_rate = config.target_learning_rate * rng.uniform(0.9, 1.1)
    noise = tuple(rng.uniform(-0.0025, 0.0025) for _ in range(config.steps))
    return target_learning_rate, noise


def _run_lr_sensitivity_trial(
    config: EffectivenessConfig,
    *,
    name: str,
    use_agent: bool,
    target_learning_rate: float,
    noise: tuple[float, ...],
) -> tuple[Any, Any]:
    experiment = (
        Experiment(name)
        .model("lr_sensitive_model", value=1.0)
        .optimizer("sgd", learning_rate=config.initial_learning_rate)
        .goal(primary_metric="loss", direction="min", target=-1.0, max_steps=config.steps)
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .state_history(max_points=config.history_max_points)
        .timeline(max_events=config.event_max_events)
        .artifacts(config.artifact_dir)
    )
    if use_agent:
        min_lr = min(1e-4, config.target_learning_rate, config.initial_learning_rate)
        experiment.agent(
            AdaptiveLRAgent(
                patience=2,
                reduce_factor=0.5,
                min_delta=1e-2,
                min_lr=min_lr,
            )
        )
        experiment.interventions(
            InterventionPolicy.learning_rate(
                max_calls=8,
                cooldown_steps=1,
                min_lr=min_lr,
                max_lr=max(0.5, config.initial_learning_rate),
                max_relative_change=0.75,
            )
        )
        experiment.rollback(monitor_metric="loss", window_steps=3, max_regression=0.5)
    bridge = experiment.bridge()

    # Ill-conditioned 2D quadratic f(x0, x1) = 0.5 * (x0^2 + 10 * x1^2).
    # At initial_lr=0.2 (= 2 / L_max), x1 oscillates at +/-1.0 unless LR is reduced.
    x0, x1 = 0.2, 1.0
    for step in range(1, config.steps + 1):
        lr = float(bridge.learning_rate() or config.initial_learning_rate)
        loss = 0.5 * (x0 * x0 + 10.0 * x1 * x1) + noise[step - 1]
        x0 = x0 - lr * x0
        x1 = x1 - lr * (10.0 * x1)
        result = bridge.observe_step(
            step=step,
            metrics={"loss": loss},
            optimization={"learning_rate": lr},
            diagnostics={"curvature_max": 10.0},
        )
        if result.should_stop:
            break

    return bridge, bridge.finish()


def _mean(values: list[float | None]) -> float | None:
    finite_values = [value for value in values if value is not None]
    return fmean(finite_values) if finite_values else None


def _mean_confidence_interval(values: list[float | None]) -> tuple[float | None, tuple[float, float] | None]:
    finite_values = [value for value in values if value is not None]
    if len(finite_values) < 2:
        return None, None
    mean = fmean(finite_values)
    deviation = stdev(finite_values)
    critical_value = _T_975.get(len(finite_values) - 1, 2.05)
    margin = critical_value * deviation / len(finite_values) ** 0.5
    return deviation, (mean - margin, mean + margin)


def _common_status(statuses: Iterable[str]) -> str:
    distinct = set(statuses)
    if not distinct:
        return "no_trials"
    if len(distinct) == 1:
        return distinct.pop()
    return "mixed"
