from __future__ import annotations

import json

import pytest

from wetrain import (
    EffectivenessConfig,
    EffectivenessTrialReport,
    Experiment,
    MemoryAgent,
    ReportAgent,
    SoakTestConfig,
    ValidationSuiteConfig,
    run_adaptive_lr_effectiveness_check,
    run_bridge_validation_suite,
    run_synthetic_bridge_soak,
    run_workload_bridge_soak,
)
from wetrain.cli import main
from wetrain.stability import effectiveness as effectiveness_module


def check_by_code(report) -> dict[str, bool]:
    return {check.code: check.passed for check in report.checks}


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seeds": ()},
        {"seeds": (7, 7)},
        {"seeds": (True, 9)},
        {"seeds": (7, 9), "min_valid_seeds": 3},
        {"min_relative_improvement": float("nan")},
    ],
)
def test_effectiveness_config_rejects_invalid_seed_and_threshold_contracts(kwargs) -> None:
    with pytest.raises(ValueError):
        EffectivenessConfig(**kwargs)


def test_synthetic_bridge_soak_validates_bounded_retention_and_artifacts(tmp_path) -> None:
    report = run_synthetic_bridge_soak(
        SoakTestConfig(
            name="unit-soak",
            steps=30,
            artifact_dir=tmp_path,
            event_max_events=20,
            history_max_points=8,
        )
    )

    checks = check_by_code(report)
    assert report.passed is True
    assert report.steps_completed == 30
    assert report.status == "max_steps_reached"
    assert checks["completed_requested_steps"] is True
    assert checks["event_retention_bounded"] is True
    assert checks["history_retention_bounded"] is True
    assert checks["memory_records_present"] is True
    assert checks["checkpoint_latest_exists"] is True
    assert checks["readiness_no_errors"] is True
    assert report.event_log["retained_events"] <= 20
    assert report.event_log["dropped_events"] > 0
    assert report.history_max_length <= 8
    assert report.memory_records >= 30
    assert report.checkpoint_count >= 30
    assert report.first_metric is not None
    assert report.final_metric is not None
    assert report.metric_improvement is not None
    assert report.metric_improvement > 0
    assert checks["primary_metric_improved"] is True
    assert report.manifest_path is not None
    assert report.manifest_path.exists()
    assert report.readiness.ready is True


def test_cli_readiness_soak_outputs_json_and_exit_code(tmp_path, capsys) -> None:
    exit_code = main(
        [
            "readiness",
            "soak",
            "--root",
            str(tmp_path),
            "--name",
            "cli-soak",
            "--steps",
            "12",
            "--event-max-events",
            "10",
            "--history-max-points",
            "5",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["passed"] is True
    assert payload["steps_completed"] == 12
    assert payload["event_log"]["retained_events"] <= 10
    assert payload["history_max_length"] <= 5
    assert payload["readiness"]["ready"] is True


def test_workload_bridge_soak_accepts_user_step_function(tmp_path) -> None:
    experiment = (
        Experiment("workload-soak")
        .model("workload_model", value=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=20)
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )

    def step_fn(ctx):
        value = ctx.bridge.graph.get("workload_model").config["value"]
        value = max(0.0, value - float(ctx.learning_rate or 0.1))
        ctx.bridge.graph.mutate_node("workload_model", value=value)
        return {
            "metrics": {"loss": value + (1.0 / (ctx.step + 1.0))},
            "optimization": {"learning_rate": ctx.learning_rate or 0.1},
            "diagnostics": {"value": value},
        }

    report = run_workload_bridge_soak(
        experiment,
        step_fn,
        SoakTestConfig(
            name="workload-soak",
            steps=20,
            artifact_dir=tmp_path,
            event_max_events=12,
            history_max_points=6,
        ),
    )

    checks = check_by_code(report)
    assert report.passed is True
    assert report.steps_completed == 20
    assert checks["primary_metric_present"] is True
    assert checks["event_retention_bounded"] is True
    assert checks["history_retention_bounded"] is True
    assert report.readiness.ready is True


def test_workload_bridge_soak_treats_goal_reached_as_success(tmp_path) -> None:
    experiment = (
        Experiment("goal-soak")
        .model("goal_model", value=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.4, max_steps=10)
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )

    def step_fn(ctx):
        return {
            "metrics": {"loss": 0.2 if ctx.step == 1 else 0.1},
            "optimization": {"learning_rate": ctx.learning_rate or 0.1},
        }

    report = run_workload_bridge_soak(
        experiment,
        step_fn,
        SoakTestConfig(
            name="goal-soak",
            steps=10,
            artifact_dir=tmp_path,
            event_max_events=12,
            history_max_points=6,
        ),
    )

    checks = check_by_code(report)
    assert report.passed is True
    assert report.status == "goal_reached"
    assert report.steps_completed == 1
    assert checks["completed_requested_steps"] is True
    assert checks["memory_records_present"] is True


def test_adaptive_lr_effectiveness_check_compares_against_baseline(tmp_path) -> None:
    report = run_adaptive_lr_effectiveness_check(
        EffectivenessConfig(
            name="unit-effectiveness",
            steps=12,
            artifact_dir=tmp_path,
            min_relative_improvement=0.1,
        )
    )

    checks = check_by_code(report)
    assert report.passed is True
    assert report.mutation_count > 0
    assert report.relative_improvement is not None
    assert report.relative_improvement >= 0.1
    assert report.agent_final_metric is not None
    assert report.baseline_final_metric is not None
    assert report.agent_final_metric < report.baseline_final_metric
    assert report.seeds == [13, 29, 47, 71, 101]
    assert len(report.trials) == 5
    assert all(isinstance(trial, EffectivenessTrialReport) and trial.valid for trial in report.trials)
    assert all(trial.baseline_steps == trial.agent_steps == report.steps for trial in report.trials)
    assert report.valid_trial_count == 5
    assert report.positive_trial_count == 5
    assert report.relative_improvement_ci95 is not None
    assert report.relative_improvement_ci95[0] > 0
    assert checks["agent_mutated_learning_rate"] is True
    assert checks["agent_improved_final_metric"] is True
    assert checks["paired_budget_equal"] is True


def test_effectiveness_excludes_nonfinite_seed_from_summary(tmp_path, monkeypatch) -> None:
    run_trial = effectiveness_module._run_lr_sensitivity_trial

    def inject_nonfinite_agent_metric(config, *, name, **kwargs):
        bridge, result = run_trial(config, name=name, **kwargs)
        if name.endswith("seed-47-agent"):
            result.state.metrics["loss"] = float("nan")
        return bridge, result

    monkeypatch.setattr(effectiveness_module, "_run_lr_sensitivity_trial", inject_nonfinite_agent_metric)
    report = run_adaptive_lr_effectiveness_check(
        EffectivenessConfig(
            name="invalid-seed-effectiveness",
            steps=8,
            artifact_dir=tmp_path,
            min_relative_improvement=0.1,
        )
    )

    invalid_trial = next(trial for trial in report.trials if trial.seed == 47)
    assert invalid_trial.valid is False
    assert "non-finite" in invalid_trial.exclusion_reason
    assert report.valid_trial_count == 4
    assert report.relative_improvement == pytest.approx(
        sum(trial.relative_improvement for trial in report.trials if trial.valid) / 4
    )
    payload = report.to_dict()
    assert payload["trials"][2]["valid"] is False
    assert payload["valid_trial_count"] == 4


def test_effectiveness_records_failed_seed_without_counting_it(tmp_path, monkeypatch) -> None:
    run_trial = effectiveness_module._run_lr_sensitivity_trial

    def fail_one_baseline(config, *, name, **kwargs):
        if name.endswith("seed-47-baseline"):
            raise RuntimeError("synthetic trial failure")
        return run_trial(config, name=name, **kwargs)

    monkeypatch.setattr(effectiveness_module, "_run_lr_sensitivity_trial", fail_one_baseline)
    report = run_adaptive_lr_effectiveness_check(
        EffectivenessConfig(name="failed-seed-effectiveness", steps=8, artifact_dir=tmp_path)
    )

    failed_trial = next(trial for trial in report.trials if trial.seed == 47)
    assert failed_trial.valid is False
    assert "synthetic trial failure" in failed_trial.exclusion_reason
    assert failed_trial.agent_status == "failed"
    assert report.valid_trial_count == 4
    assert check_by_code(report)["baseline_completed"] is False
    assert report.passed is False


def test_bridge_validation_suite_runs_batch_cases(tmp_path) -> None:
    report = run_bridge_validation_suite(
        ValidationSuiteConfig(
            name="unit-validation",
            artifact_dir=tmp_path,
            smoke_steps=12,
            retention_steps=18,
            effectiveness_steps=12,
            event_max_events=16,
            history_max_points=8,
            retention_event_max_events=8,
            retention_history_max_points=4,
        )
    )

    checks = check_by_code(report)
    assert report.passed is True
    assert len(report.soak_reports) == 2
    assert report.effectiveness.passed is True
    assert checks["all_soaks_passed"] is True
    assert checks["effectiveness_passed"] is True


def test_cli_readiness_batch_outputs_json_and_exit_code(tmp_path, capsys) -> None:
    exit_code = main(
        [
            "readiness",
            "batch",
            "--root",
            str(tmp_path),
            "--name",
            "cli-validation",
            "--smoke-steps",
            "10",
            "--retention-steps",
            "12",
            "--effectiveness-steps",
            "12",
            "--event-max-events",
            "12",
            "--history-max-points",
            "6",
            "--retention-event-max-events",
            "6",
            "--retention-history-max-points",
            "3",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["passed"] is True
    assert payload["summary"]["soak_total"] == 2
    assert payload["effectiveness"]["passed"] is True
    assert payload["effectiveness"]["mutation_count"] > 0


def test_cli_readiness_workload_loads_factory(tmp_path, capsys) -> None:
    module_path = tmp_path / "workload_factory.py"
    module_path.write_text(
        """
from wetrain import Experiment, MemoryAgent, ReportAgent

def build():
    experiment = (
        Experiment("factory-soak")
        .model("factory_model", value=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )

    def step(ctx):
        value = ctx.bridge.graph.get("factory_model").config["value"]
        value = max(0.0, value - float(ctx.learning_rate or 0.1))
        ctx.bridge.graph.mutate_node("factory_model", value=value)
        return {
            "metrics": {"loss": value + (1.0 / (ctx.step + 1.0))},
            "optimization": {"learning_rate": ctx.learning_rate or 0.1},
        }

    return experiment, step
""",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "readiness",
            "workload",
            "--factory",
            f"{module_path}:build",
            "--root",
            str(tmp_path),
            "--steps",
            "10",
            "--event-max-events",
            "10",
            "--history-max-points",
            "5",
            "--json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert payload["passed"] is True
    assert payload["name"] == "factory-soak"
    assert payload["steps_completed"] == 10
    assert payload["readiness"]["ready"] is True


def test_cli_readiness_workload_reports_missing_factory_file(tmp_path) -> None:
    missing = tmp_path / "missing_factory.py"

    with pytest.raises(SystemExit, match="Workload module file not found"):
        main(["readiness", "workload", "--factory", f"{missing}:build"])
