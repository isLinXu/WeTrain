from __future__ import annotations

import json

from wetrain import (
    AdaptiveLRAgent,
    Experiment,
    Graph,
    GraphNode,
    InterventionPolicy,
    InterventionRule,
    LLMAdvisorAgent,
    LLMConfig,
    LossSpikeRollbackAgent,
    OpenAICompatibleLLMClient,
    ProductionReadinessChecker,
    SwitchOptimizerAgent,
)
from wetrain.cli import main


def issue_codes(report) -> set[str]:
    return {issue.code for issue in report.issues}


def test_experiment_readiness_accepts_guarded_mutating_agent() -> None:
    experiment = (
        Experiment("ready-experiment")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .agent(AdaptiveLRAgent())
        .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=2, min_lr=1e-5, max_lr=0.2))
        .rollback(monitor_metric="loss", window_steps=3, max_regression=0.1)
        .state_history(max_points=100)
        .timeline(max_events=200)
    )

    report = experiment.readiness()

    assert report.ready is True
    assert "intervention_policy_missing" not in issue_codes(report)
    assert "rollback_missing" not in issue_codes(report)


def test_readiness_blocks_high_risk_agent_without_governance() -> None:
    experiment = (
        Experiment("risky-experiment")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .agent(SwitchOptimizerAgent("adam", trigger_loss=1.0, learning_rate=0.01))
    )

    report = experiment.readiness()

    assert report.ready is False
    assert "intervention_policy_missing" in issue_codes(report)
    assert "high_risk_agent_guard_missing" in issue_codes(report)


def test_readiness_requires_a_rule_for_every_planned_training_mutation() -> None:
    experiment = (
        Experiment("partial-governance")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=10)
        .agent(SwitchOptimizerAgent("adam", trigger_loss=1.0, learning_rate=0.01))
        .interventions(InterventionPolicy(rules={
            "switch_optimizer": InterventionRule(max_calls=2),
        }))
    )

    report = experiment.readiness()

    issue = next(item for item in report.issues if item.code == "intervention_policy_missing")
    assert report.ready is False
    assert issue.context["actions"] == ["adjust_learning_rate"]


def test_readiness_requires_explicit_restore_rule_for_rollback_agents() -> None:
    experiment = (
        Experiment("rollback-agent-without-restore-rule")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=10)
        .agent(LossSpikeRollbackAgent(spike_threshold=2.0))
    )

    report = experiment.readiness()

    issue = next(item for item in report.issues if item.code == "intervention_policy_missing")
    assert report.ready is False
    assert issue.context["actions"] == ["restore_checkpoint"]


def test_readiness_accepts_composed_restore_policy_for_rollback_agents() -> None:
    experiment = (
        Experiment("rollback-agent-with-restore-rule")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .agent(LossSpikeRollbackAgent(spike_threshold=2.0))
        .interventions(InterventionPolicy.learning_rate(max_calls=3).with_restore_checkpoint(max_calls=1))
        .rollback(monitor_metric="loss", window_steps=2, max_regression=0.1)
        .state_history(max_points=100)
        .timeline(max_events=200)
    )

    report = experiment.readiness()

    assert "intervention_policy_missing" not in issue_codes(report)


def test_readiness_detects_cloud_llm_key_and_token_risks(monkeypatch) -> None:
    monkeypatch.delenv("CLOUD_LLM_KEY", raising=False)
    agent = LLMAdvisorAgent(
        client=OpenAICompatibleLLMClient(
            LLMConfig.cloud(
                base_url="https://example.test/v1",
                model="cloud-model",
                api_key_env="CLOUD_LLM_KEY",
                max_tokens=None,
            )
        ),
        trigger_every_steps=1,
    )
    experiment = (
        Experiment("llm-risk")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .agent(agent)
    )

    report = ProductionReadinessChecker().check_experiment(experiment)

    assert report.ready is False
    assert "llm_api_key_missing" in issue_codes(report)
    assert "llm_max_tokens_unbounded" in issue_codes(report)
    assert "llm_advisor_frequency_high" in issue_codes(report)


def test_readiness_detects_distributed_graph_gap() -> None:
    graph = Graph().add_node(
        GraphNode(
            name="torch_model",
            kind="model",
            config={"execution_mode": "ddp", "execution_world_size": 2},
        )
    )
    experiment = Experiment("distributed-risk", graph=graph).goal(max_steps=1, target=0.1)

    report = experiment.readiness()

    assert report.ready is False
    assert "distributed_not_production_ready" in issue_codes(report)


def test_readiness_accepts_synced_ddp_without_structural_mutations() -> None:
    graph = Graph().add_node(
        GraphNode(
            name="torch_model",
            kind="model",
            config={
                "execution_mode": "ddp",
                "execution_world_size": 2,
                "execution_metric_sync": True,
            },
        )
    )
    experiment = Experiment("distributed-synced", graph=graph).goal(max_steps=1, target=0.1)

    report = experiment.readiness()

    codes = issue_codes(report)
    assert "distributed_not_production_ready" not in codes
    assert "distributed_sharded_backend_unverified" not in codes


def test_readiness_warns_for_synced_ddp_structural_mutations() -> None:
    graph = (
        Graph()
        .add_node(
            GraphNode(
                name="torch_model",
                kind="model",
                config={
                    "execution_mode": "ddp",
                    "execution_world_size": 2,
                    "execution_metric_sync": True,
                },
            )
        )
        .add_node(
            GraphNode(
                name="optimizer",
                kind="optimizer",
                config={"name": "sgd", "learning_rate": 0.1},
            )
        )
    )
    experiment = (
        Experiment("distributed-synced-structural", graph=graph)
        .goal(max_steps=1, target=0.1)
        .agent(SwitchOptimizerAgent("adam", trigger_loss=1.0, learning_rate=0.01))
    )

    report = experiment.readiness()

    codes = issue_codes(report)
    assert "distributed_not_production_ready" not in codes
    assert "distributed_sharded_backend_unverified" in codes
    issue = next(item for item in report.issues if item.code == "distributed_sharded_backend_unverified")
    assert issue.context["actions"] == ["switch_optimizer"]


def test_readiness_warns_when_async_agent_staleness_is_unbounded() -> None:
    experiment = (
        Experiment("async-unbounded-staleness")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .agent(AdaptiveLRAgent())
        .interventions(InterventionPolicy.learning_rate(max_calls=2))
        .async_agents(max_staleness=None)
    )

    report = experiment.readiness()

    assert "async_agent_staleness_unbounded" in issue_codes(report)


def test_readiness_accepts_bounded_async_agent_staleness() -> None:
    experiment = (
        Experiment("async-bounded-staleness")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .agent(AdaptiveLRAgent())
        .interventions(InterventionPolicy.learning_rate(max_calls=2))
        .async_agents(max_staleness=2)
    )

    report = experiment.readiness()

    assert "async_agent_staleness_unbounded" not in issue_codes(report)


def test_manifest_readiness_checks_artifact_integrity(tmp_path) -> None:
    checkpoint = tmp_path / "step-00001.json"
    checkpoint.write_text("{}", encoding="utf-8")
    manifest = {
        "experiment": "manifest-run",
        "status": "goal_reached",
        "artifacts": {
            "latest_checkpoint": str(checkpoint),
            "memory_path": str(tmp_path / "missing.jsonl"),
            "memory_records": 0,
            "report": None,
        },
        "event_log": {"max_events": None},
    }

    report = ProductionReadinessChecker().check_manifest(manifest)

    assert report.ready is True
    assert "latest_checkpoint_missing" not in issue_codes(report)
    assert "memory_path_missing" in issue_codes(report)
    assert "run_report_missing" in issue_codes(report)
    assert report.summary()["warning"] >= 3


def test_cli_readiness_artifact_reports_json_and_exit_code(tmp_path, capsys) -> None:
    run_dir = tmp_path / "run-a"
    run_dir.mkdir()
    manifest = {
        "experiment": "run-a",
        "status": "failed",
        "artifacts": {
            "latest_checkpoint": str(run_dir / "missing.json"),
            "memory_path": "",
            "memory_records": 0,
            "report": None,
        },
        "event_log": {"max_events": None},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    exit_code = main(["readiness", "artifact", "--root", str(tmp_path), "--run", "run-a", "--json"])
    payload = json.loads(capsys.readouterr().out)

    assert exit_code == 2
    assert payload["ready"] is False
    assert "latest_checkpoint_missing" in {issue["code"] for issue in payload["issues"]}


def test_readiness_requires_supervisor_for_structural_high_risk_even_with_rollback() -> None:
    experiment = (
        Experiment("structural-rollback-only")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .interventions(InterventionPolicy())
        .rollback(monitor_metric="loss", window_steps=2, max_regression=0.1)
        .agent(SwitchOptimizerAgent("adam", trigger_loss=1.0, learning_rate=0.01))
    )

    report = experiment.readiness()

    assert report.ready is False
    assert "high_risk_agent_guard_missing" in issue_codes(report)


def test_readiness_inspects_nested_composite_and_chained_agent_plans() -> None:
    from wetrain.orchestration.composite import ChainedAgent

    experiment = (
        Experiment("nested-high-risk")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .agent(ChainedAgent([SwitchOptimizerAgent("adam", trigger_loss=1.0, learning_rate=0.01)]))
    )

    report = experiment.readiness()

    assert report.ready is False
    assert "high_risk_agent_guard_missing" in issue_codes(report)
    assert "intervention_policy_missing" in issue_codes(report)


def test_readiness_reports_agent_plan_failure_instead_of_silently_passing() -> None:
    from wetrain import BaseAgent

    class BrokenPlanAgent(BaseAgent):
        name = "broken-plan"

        def decide(self, graph, state):
            return None

        def apply(self, graph, mutations, decision) -> None:
            pass

        def plan(self, goal):
            raise RuntimeError("plan boom")

    experiment = (
        Experiment("broken-plan-exp")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .agent(BrokenPlanAgent())
    )

    report = experiment.readiness()

    assert report.ready is False
    assert "agent_plan_failed" in issue_codes(report)


def test_experiment_readiness_gate_blocks_unready_bridge_and_records_ready_node() -> None:
    import pytest

    blocked = (
        Experiment("unready-gated")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .agent(SwitchOptimizerAgent("adam", trigger_loss=1.0, learning_rate=0.01))
        .readiness_gate(True)
    )
    with pytest.raises(ValueError, match="high_risk_agent_guard_missing"):
        blocked.bridge()

    ready_bridge = (
        Experiment("ready-gated")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.01, max_steps=10)
        .agent(AdaptiveLRAgent())
        .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=1, min_lr=1e-5, max_lr=0.2))
        .rollback(monitor_metric="loss", window_steps=2, max_regression=0.1)
        .readiness_gate(True)
        .bridge()
    )
    assert "readiness" in ready_bridge.graph.nodes
    assert ready_bridge.graph.get("readiness").config["ready"] is True


def test_manifest_readiness_checks_governance_audit_warnings(tmp_path) -> None:
    ckpt = tmp_path / "ckpt.json"
    mem = tmp_path / "records.jsonl"
    ckpt.write_text("{}", encoding="utf-8")
    mem.write_text("", encoding="utf-8")
    manifest = {
        "experiment": "audit-warn",
        "status": "goal_reached",
        "artifacts": {
            "latest_checkpoint": str(ckpt),
            "memory_path": str(mem),
            "memory_records": 1,
            "report": {"summary": "ok"},
        },
        "event_log": {"max_events": 100},
        "governance_audit": {
            "policy_configured": False,
            "executed_actions": 2,
            "rsi_blocks": 1,
        },
    }

    report = ProductionReadinessChecker().check_manifest(manifest)

    codes = issue_codes(report)
    assert "manifest_governance_policy_missing" in codes
    assert "manifest_rsi_safety_blocked" in codes
