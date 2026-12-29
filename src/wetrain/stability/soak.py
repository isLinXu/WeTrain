"""Soak test runners for bridge stability validation."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict
from typing import Any

from ..agents import AdaptiveLRAgent, MemoryAgent, ReportAgent
from ..core.experiment import Experiment
from ..core.runtime_types import RuntimeResult
from ..governance import InterventionPolicy
from .config import SoakTestConfig
from .helpers import (
    checkpoint_count,
    latest_checkpoint_exists,
    load_manifest,
    manifest_path,
    memory_records,
    metric_improvement,
    metric_is_improved,
    metric_values,
    safe_float,
)
from .reports import SoakTestCheck, SoakTestReport

WorkloadStepFn = Callable[..., Mapping[str, Any]]


def run_synthetic_bridge_soak(config: SoakTestConfig | None = None) -> SoakTestReport:
    """Run a deterministic external-loop soak test through GenericTrainingBridge."""

    config = config or SoakTestConfig()
    experiment = (
        Experiment(config.name)
        .model("synthetic_model", value=1.0)
        .optimizer("sgd", learning_rate=config.learning_rate)
        .goal(primary_metric="loss", direction="min", target=config.target_loss, max_steps=config.steps)
        .agent(AdaptiveLRAgent(patience=8, reduce_factor=0.5, min_delta=1e-7, min_lr=1e-6))
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=16,
                cooldown_steps=4,
                min_lr=1e-6,
                max_lr=max(config.learning_rate * 2.0, config.learning_rate + 1e-6),
                max_relative_change=0.75,
            )
        )
        .rollback(monitor_metric="loss", window_steps=5, max_regression=0.25)
        .state_history(max_points=config.history_max_points)
        .timeline(max_events=config.event_max_events)
        .artifacts(config.artifact_dir)
    )
    experiment.enable_checkpoints = config.enable_checkpoints
    experiment.enable_memory = config.enable_memory
    bridge = experiment.bridge()

    value = 1.0
    for step in range(1, config.steps + 1):
        lr = bridge.graph.get("optimizer").config["learning_rate"]
        value = max(0.0, value - (lr * 0.05))
        loss = (1.0 / (step + 1.0)) + (value * 0.001) + 1e-6
        bridge.graph.mutate_node("synthetic_model", value=value)
        result = bridge.observe_step(
            step=step,
            metrics={"loss": loss, "gradient_norm": value + (1.0 / (step + 1.0))},
            optimization={"learning_rate": lr},
            runtime={"soak_step": float(step)},
            data={"batch_size": 1.0},
            diagnostics={"synthetic_value": value},
        )
        if result.should_stop:
            break

    runtime_result = bridge.finish()
    return build_soak_report(config, bridge, runtime_result)


def run_workload_bridge_soak(
    experiment: Experiment,
    step_fn: WorkloadStepFn,
    config: SoakTestConfig | None = None,
) -> SoakTestReport:
    """Run a workload through soak checks, preserving its metric/direction/target.

    The soak config controls the step budget and artifacts. Its target_loss is
    only for the synthetic workload; target=None here means no target stop.
    """

    from .helpers import normalize_workload_output
    from .reports import WorkloadStepContext

    if config is None:
        config = SoakTestConfig(name=experiment.name, steps=experiment.goal_config.max_steps)
    experiment.name = config.name
    experiment.goal_config.max_steps = config.steps
    experiment.artifacts(config.artifact_dir)
    experiment.state_history(max_points=config.history_max_points)
    experiment.timeline(max_events=config.event_max_events)
    experiment.enable_checkpoints = config.enable_checkpoints
    experiment.enable_memory = config.enable_memory
    bridge = experiment.bridge()

    for step in range(1, config.steps + 1):
        try:
            output = step_fn(WorkloadStepContext(step=step, bridge=bridge, learning_rate=bridge.learning_rate()))
        except Exception as exc:  # noqa: BLE001
            recovered = bridge.observe_error(exc, step=step)
            if recovered:
                continue
            bridge.state.status = "failed"
            bridge.state.diagnostics["soak_exception"] = repr(exc)
            break
        normalized = normalize_workload_output(output)
        result = bridge.observe_step(normalized, step=step)
        if result.should_stop:
            break

    runtime_result = bridge.finish()
    return build_soak_report(config, bridge, runtime_result)


def build_soak_report(config: SoakTestConfig, bridge: Any, runtime_result: RuntimeResult) -> SoakTestReport:
    from ..ops.readiness import ProductionReadinessChecker

    manifest_path_val = manifest_path(runtime_result.graph.snapshot())
    manifest = load_manifest(manifest_path_val)
    readiness = ProductionReadinessChecker().check_manifest(manifest or {}, target=config.name)

    event_stats = runtime_result.events.stats()
    memory_records_count = memory_records(manifest, bridge)
    checkpoint_count_val = checkpoint_count(manifest)
    history_max_length = max((len(series) for series in runtime_result.state.history.values()), default=0)
    metric_values_list = metric_values(manifest, bridge, bridge.goal.primary_metric)
    if not metric_values_list:
        raw_values = [
            safe_float(value)
            for _, value in (runtime_result.state.metric_history(bridge.goal.primary_metric) or [])
        ]
        metric_values_list = [value for value in raw_values if value is not None]
    first_metric = metric_values_list[0] if metric_values_list else None
    final_metric = safe_float(runtime_result.state.metric(bridge.goal.primary_metric))
    best_metric = safe_float(runtime_result.state.best_metric)
    metric_improvement_val = metric_improvement(first_metric, final_metric, bridge.goal.direction)
    target_reached = (
        runtime_result.state.status == "goal_reached"
        and final_metric is not None
        and safe_float(bridge.goal.target) is not None
        and bool(bridge.goal.reached(final_metric))
    )
    terminal_success = runtime_result.state.status == "max_steps_reached" or target_reached
    effective_metric = target_reached or metric_is_improved(first_metric, final_metric, bridge.goal.direction)
    completed_or_goal_reached = runtime_result.state.step == config.steps or target_reached
    intervention_counts = {
        str(action): int(count)
        for action, count in bridge.intervention_tracker.to_dict().get("counts", {}).items()
    }

    checks = [
        SoakTestCheck(
            code="completed_requested_steps",
            passed=completed_or_goal_reached,
            message="Bridge completed the requested steps or reached the goal early.",
            context={"step": runtime_result.state.step, "requested": config.steps, "status": runtime_result.state.status},
        ),
        SoakTestCheck(
            code="primary_metric_present",
            passed=final_metric is not None,
            message="A finite numeric primary metric was reported by the workload.",
            context={"primary_metric": bridge.goal.primary_metric},
        ),
        SoakTestCheck(
            code="terminal_status",
            passed=terminal_success,
            message="Run reached the step limit or a verified goal.",
            context={"status": runtime_result.state.status, "target_reached": target_reached},
        ),
        SoakTestCheck(
            code="primary_metric_improved",
            passed=effective_metric,
            message="Primary metric improved during the run or reached the target.",
            context={
                "first_metric": first_metric,
                "final_metric": final_metric,
                "direction": bridge.goal.direction,
                "target": bridge.goal.target,
                "target_reached": target_reached,
                "improvement": metric_improvement_val,
            },
        ),
        SoakTestCheck(
            code="no_agent_errors",
            passed=not bool(runtime_result.state.query("agent_errors")),
            message="No agent errors were recorded.",
            context={"agent_errors": runtime_result.state.query("agent_errors") or []},
        ),
        SoakTestCheck(
            code="event_retention_bounded",
            passed=event_stats["retained_events"] <= config.event_max_events,
            message="Event log respected bounded retention.",
            context=event_stats,
        ),
        SoakTestCheck(
            code="history_retention_bounded",
            passed=history_max_length <= config.history_max_points,
            message="State history respected bounded retention.",
            context={"history_max_length": history_max_length, "max_points": config.history_max_points},
        ),
        SoakTestCheck(
            code="manifest_written",
            passed=manifest_path_val is not None and manifest_path_val.exists(),
            message="Artifact manifest was written.",
            context={"manifest_path": str(manifest_path_val) if manifest_path_val is not None else None},
        ),
        SoakTestCheck(
            code="checkpoint_latest_exists",
            passed=(not config.enable_checkpoints) or latest_checkpoint_exists(manifest),
            message="Latest checkpoint exists when checkpoints are enabled.",
            context={"checkpoint_count": checkpoint_count_val},
        ),
        SoakTestCheck(
            code="memory_records_present",
            passed=(not config.enable_memory) or memory_records_count >= runtime_result.state.step,
            message="Memory records were persisted for the soak run.",
            context={"memory_records": memory_records_count, "steps": runtime_result.state.step},
        ),
        SoakTestCheck(
            code="readiness_no_errors",
            passed=readiness.ready,
            message="Production readiness checker found no blocking artifact issues.",
            context=readiness.summary(),
        ),
    ]
    passed = all(check.passed for check in checks)
    return SoakTestReport(
        name=config.name,
        passed=passed,
        steps_requested=config.steps,
        steps_completed=runtime_result.state.step,
        status=runtime_result.state.status,
        checks=checks,
        readiness=readiness,
        manifest_path=manifest_path_val,
        event_log=event_stats,
        memory_records=memory_records_count,
        checkpoint_count=checkpoint_count_val,
        history_max_length=history_max_length,
        first_metric=first_metric,
        final_metric=final_metric,
        best_metric=best_metric,
        metric_improvement=metric_improvement_val,
        intervention_counts=intervention_counts,
        goal=asdict(bridge.goal),
    )
