from __future__ import annotations

import json
from math import isnan

import pytest

from wetrain import (
    AgentDecision,
    Experiment,
    ExperimentMemory,
    GenericTrainingBridge,
    Goal,
    Graph,
    GraphNode,
    InterventionPolicy,
    InterventionRule,
    MemoryAgent,
    ReportAgent,
    RuntimeAgentCoordinator,
)


def graph() -> Graph:
    return Graph().add_node(
        GraphNode(name="optimizer", kind="optimizer", config={"name": "sgd", "learning_rate": 0.1})
    )


class StepOneLRAgent:
    name = "step-one-lr-agent"

    def observe(self, state):
        return None

    def decide(self, graph, state):
        if state.step != 1:
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason="external loop requested lr tuning",
            payload={"learning_rate": 0.02},
        )

    def apply(self, graph, mutations, decision):
        mutations.set_learning_rate(decision.payload["learning_rate"])

    def plan(self, goal):
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "adjust lr from an external training loop",
            "actions": ["adjust_learning_rate"],
        }


class SwitchPlanAgent(StepOneLRAgent):
    name = "switch-plan-agent"

    def decide(self, graph, state):
        if state.step != 1:
            return None
        return AgentDecision(
            action="switch_optimizer",
            reason="replace optimizer from an external loop",
            payload={"optimizer_name": "adam"},
        )

    def apply(self, graph, mutations, decision):
        mutations.switch_optimizer("adam", learning_rate=0.03)

    def plan(self, goal):
        return {
            "agent": self.name,
            "goal_metric": goal.primary_metric,
            "strategy": "replace optimizer",
            "actions": ["switch_optimizer"],
        }


def test_bridge_observe_step_drives_agent_mutation() -> None:
    bridge = GenericTrainingBridge(
        experiment_name="external-loop",
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=3),
        agents=[StepOneLRAgent()],
        intervention_policy=InterventionPolicy.learning_rate(max_calls=3),
    )

    result = bridge.observe_step(
        step=1,
        metrics={"loss": 1.0},
        optimization={"learning_rate": 0.1},
    )

    assert result.primary_metric == 1.0
    assert result.should_stop is False
    assert result.last_mutation is not None
    assert result.last_mutation.action == "set_learning_rate"
    assert bridge.graph.get("optimizer").config["learning_rate"] == 0.02
    assert bridge.state.learning_rate == 0.02
    assert bridge.state.best_metric == 1.0
    assert bridge.state.query("loss", aggregation="last") == 1.0
    assert "step-one-lr-agent executed adjust_learning_rate" in "\n".join(bridge.event_log.timeline())


def test_approved_agent_stop_propagates_through_foreign_bridge() -> None:
    class StopAgent:
        name = "foreign-stop-agent"

        def decide(self, graph, state):
            if state.step == 1:
                return AgentDecision("stop_training", "stop after the first native update")
            return None

        def apply(self, graph, mutations, decision):
            mutations.request_stop(decision.reason, status="stopped")

    bridge = GenericTrainingBridge(
        experiment_name="foreign-stop",
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", max_steps=5),
        agents=[StopAgent()],
    )

    result = bridge.observe_step(step=1, metrics={"loss": 1.0})

    assert result.should_stop is True
    assert result.state.status == "stopped"
    assert bridge.intervention_tracker.counts == {"stop_training": 1}


def test_bridge_reports_goal_and_max_steps_stop_signals() -> None:
    goal_bridge = GenericTrainingBridge(
        experiment_name="goal-bridge",
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", target=0.5, max_steps=5),
    )
    goal_result = goal_bridge.observe_step(step=1, metrics={"loss": 0.4})

    assert goal_result.goal_reached is True
    assert goal_result.should_stop is True
    assert goal_bridge.state.status == "goal_reached"

    max_bridge = GenericTrainingBridge(
        experiment_name="max-bridge",
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=2),
    )
    max_result = max_bridge.observe_step(step=2, metrics={"loss": 1.0})

    assert max_result.max_steps_reached is True
    assert max_result.should_stop is True
    assert max_bridge.state.status == "max_steps_reached"


def test_non_finite_primary_metric_does_not_poison_bridge_goal_state() -> None:
    bridge = GenericTrainingBridge(
        experiment_name="non-finite-metric",
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", target=0.5, max_steps=5),
    )

    first = bridge.observe_step(step=1, metrics={"loss": 1.0}, save_checkpoint=False)
    second = bridge.observe_step(step=2, metrics={"loss": float("nan")}, save_checkpoint=False)

    assert first.primary_metric == 1.0
    assert second.primary_metric is None
    assert second.goal_reached is False
    assert bridge.state.best_metric == 1.0
    assert bridge.state.goal_progress is None
    # Keep raw telemetry so a configured loss-spike recovery Agent can see divergence.
    assert isnan(bridge.state.history["loss"][-1][1])


def test_experiment_bridge_preview_uses_runtime_coordinator_config(tmp_path) -> None:
    coordinator = RuntimeAgentCoordinator(
        action_priorities={"switch_optimizer": 0.9, "adjust_learning_rate": 0.1},
    )
    experiment = (
        Experiment("coordinator-preview")
        .optimizer("sgd", learning_rate=0.1)
        .agent(StepOneLRAgent())
        .agent(SwitchPlanAgent())
        .interventions(InterventionPolicy(rules={
            "adjust_learning_rate": InterventionRule(max_calls=3),
            "switch_optimizer": InterventionRule(max_calls=3),
        }))
        .artifacts(tmp_path)
    )

    bridge = experiment.bridge(agent_coordinator=coordinator)

    assert bridge.agent_coordinator is coordinator
    assert [item["action"] for item in bridge.agent_plan["coordination"]["selected"]] == [
        "switch_optimizer",
    ]
    assert bridge.agent_plan["coordination"]["strategy"] == "PriorityWinsStrategy"
    bridge.finish(run_agents=False)


def test_experiment_run_shares_runtime_coordinator_with_plan_preview(tmp_path) -> None:
    coordinator = RuntimeAgentCoordinator(
        action_priorities={"switch_optimizer": 0.9, "adjust_learning_rate": 0.1},
    )
    experiment = (
        Experiment(
            "coordinator-managed-run",
            enable_checkpoints=False,
            enable_memory=False,
        )
        .optimizer("sgd", learning_rate=0.1)
        .agent(StepOneLRAgent())
        .agent(SwitchPlanAgent())
        .interventions(InterventionPolicy(rules={
            "adjust_learning_rate": InterventionRule(max_calls=3),
            "switch_optimizer": InterventionRule(max_calls=3),
        }))
        .goal(primary_metric="loss", direction="min", max_steps=1)
        .runtime(lambda _ctx: {"metrics": {"loss": 1.0}})
        .artifacts(tmp_path)
    )

    result = experiment.run(agent_coordinator=coordinator)

    assert result.graph.get("optimizer").config["name"] == "adam"
    assert result.graph.get("optimizer").config["learning_rate"] == pytest.approx(0.03)
    assert experiment.plan_bundle is not None
    assert [item["action"] for item in experiment.plan_bundle.coordination["selected"]] == [
        "switch_optimizer",
    ]


def test_bridge_finish_runs_terminal_agents_and_writes_artifacts(tmp_path) -> None:
    experiment = (
        Experiment("bridge-artifacts")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=2)
        .agent(MemoryAgent())
        .agent(ReportAgent())
        .artifacts(tmp_path)
    )
    bridge = experiment.bridge()

    bridge.observe_step(step=1, metrics={"loss": 1.0})
    result = bridge.finish(status="max_steps_reached")

    assert result.report is not None
    assert result.report.status == "max_steps_reached"
    assert result.report.final_metric == 1.0

    assert bridge.memory is not None
    records = bridge.memory.records()
    assert len(records) >= 2
    assert records[-1]["tags"]["status"] == "max_steps_reached"

    manifest_path = tmp_path / "bridge-artifacts" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["status"] == "max_steps_reached"
    assert manifest["artifacts"]["memory_records"] >= 2
    assert result.graph.get("artifact_manifest").config["path"] == str(manifest_path)


def test_bridge_intervention_policy_blocks_external_loop_agent() -> None:
    class AlwaysLRAgent(StepOneLRAgent):
        name = "always-lr-agent"

        def decide(self, graph, state):
            return AgentDecision(
                action="adjust_learning_rate",
                reason="always tune lr",
                payload={"learning_rate": 0.01},
            )

    bridge = GenericTrainingBridge(
        experiment_name="governed-bridge",
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=3),
        agents=[AlwaysLRAgent()],
        intervention_policy=InterventionPolicy.learning_rate(max_calls=1),
    )

    first = bridge.observe_step(step=1, metrics={"loss": 1.0})
    second = bridge.observe_step(step=2, metrics={"loss": 1.0})

    assert first.last_mutation is not None
    assert second.last_mutation is None
    assert bridge.graph.get("optimizer").config["learning_rate"] == 0.01
    assert bridge.state.query("intervention_counts") == {"adjust_learning_rate": 1}
    assert "action budget exhausted" in bridge.state.query("intervention_blocked_reason")
    assert "intervention_blocked" in "\n".join(bridge.event_log.timeline())


def test_bridge_observe_error_allows_recovery_agent_path(tmp_path) -> None:
    from wetrain import CheckpointManager, RecoveryAgent

    memory = ExperimentMemory(tmp_path / "records.jsonl")
    bridge = GenericTrainingBridge(
        experiment_name="recoverable-bridge",
        graph=graph(),
        goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=3),
        agents=[RecoveryAgent(), MemoryAgent()],
        checkpoint_manager=CheckpointManager(tmp_path / "checkpoints"),
        memory=memory,
        intervention_policy=InterventionPolicy(rules={
            "restore_checkpoint": InterventionRule(max_calls=3),
        }),
    )

    bridge.observe_step(step=1, metrics={"loss": 1.0})
    recovered = bridge.observe_error(RuntimeError("boom"), step=2)

    assert recovered is True
    assert bridge.state.status == "running"
    assert bridge.state.step == 1
    assert "runtime_recovered" in "\n".join(bridge.event_log.timeline())


@pytest.mark.parametrize('status', ['stopped_by_operator', 'stopped', 'failed', 'goal_reached', 'max_steps_reached'])
@pytest.mark.parametrize('can_recover', [False, True])
def test_error_telemetry_preserves_terminal_state(status, can_recover):
    from wetrain import BaseAgent

    calls = []

    class ObserveRecovery(BaseAgent):
        name = 'must-not-run'

        def observe(self, state):
            calls.append(state.status)

    bridge = GenericTrainingBridge('terminal-errors', graph(), Goal(max_steps=100), agents=[ObserveRecovery()])
    bridge.state.status = status
    assert not bridge.observe_error(RuntimeError('late error'), can_recover=can_recover)
    assert bridge.state.status == status
    assert bridge.state.diagnostics['can_recover'] is False
    assert 'late error' in bridge.state.diagnostics['exception']
    assert any(event.kind == 'runtime_error' for event in bridge.event_log.events)
    result = bridge.observe_step(step=1, metrics={'loss': 1.0}, save_checkpoint=False)
    assert result.should_stop
    assert calls == []


def test_active_error_still_runs_recovery_agent():
    from wetrain import AgentDecision, BaseAgent

    calls = []

    class Recovery(BaseAgent):
        name = 'recovery-control'

        def observe(self, state):
            calls.append(state.status)

        def decide(self, graph, state):
            return None

    bridge = GenericTrainingBridge('active-error', graph(), Goal(max_steps=100), agents=[Recovery()])
    bridge.state.status = 'running'
    assert not bridge.observe_error(RuntimeError('active failure'), can_recover=True)
    assert calls == ['error']
    assert bridge.state.status == 'error'
    assert bridge.state.diagnostics['can_recover'] is True


def test_experiment_coordination_agent_priorities_breaks_same_action_tie() -> None:
    from wetrain import BaseAgent

    class NamedLRAgent(BaseAgent):
        def __init__(self, name: str, lr: float) -> None:
            self.name = name
            self._lr = lr

        def observe(self, state) -> None:
            pass

        def decide(self, graph, state):
            return AgentDecision(
                action="adjust_learning_rate",
                reason=f"{self.name} lr={self._lr}",
                payload={"learning_rate": self._lr},
            )

        def apply(self, graph, mutations, decision) -> None:
            mutations.set_learning_rate(decision.payload["learning_rate"])

    bridge = (
        Experiment("coord-agent-priority")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=3)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, min_lr=1e-4, max_lr=0.5))
        .coordination(agent_priorities={"first": 0.5, "second": 0.9})
        .agent(NamedLRAgent("first", 0.08))
        .agent(NamedLRAgent("second", 0.02))
        .bridge()
    )
    bridge.observe_step(step=1, metrics={"loss": 1.0})
    assert bridge.state.learning_rate == 0.02
    assert len(bridge.blackboard.conflicts) == 1
    assert bridge.blackboard.conflicts[0].selected.agent_name == "second"


def test_experiment_coordination_supports_merge_same_action_strategy() -> None:
    from wetrain import BaseAgent, MergeSameActionStrategy

    class NamedLRAgent(BaseAgent):
        def __init__(self, name: str, lr: float) -> None:
            self.name = name
            self._lr = lr

        def observe(self, state) -> None:
            pass

        def decide(self, graph, state):
            return AgentDecision(
                action="adjust_learning_rate",
                reason=f"{self.name} lr={self._lr}",
                payload={"learning_rate": self._lr},
            )

        def apply(self, graph, mutations, decision) -> None:
            mutations.set_learning_rate(decision.payload["learning_rate"])

    bridge = (
        Experiment("coord-merge")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=3)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, min_lr=1e-4, max_lr=0.5))
        .coordination(strategy=MergeSameActionStrategy())
        .agent(NamedLRAgent("first", 0.06))
        .agent(NamedLRAgent("second", 0.02))
        .bridge()
    )
    bridge.observe_step(step=1, metrics={"loss": 1.0})
    assert bridge.state.learning_rate == 0.04


def test_bridge_governance_audit_summarizes_blocks_and_executions(tmp_path) -> None:
    from wetrain import BaseAgent

    class ProbeAgent(BaseAgent):
        name = "probe"

        def __init__(self) -> None:
            self._step = 0

        def observe(self, state) -> None:
            self._step = state.step

        def decide(self, graph, state):
            lr = 0.05 if self._step == 1 else 99.0
            return AgentDecision(
                action="adjust_learning_rate",
                reason="step probe",
                payload={"learning_rate": lr},
            )

        def apply(self, graph, mutations, decision) -> None:
            mutations.set_learning_rate(decision.payload["learning_rate"])

    bridge = (
        Experiment("audit-bridge")
        .model("m", value=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=3)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=1e-4, max_lr=0.2))
        .artifacts(tmp_path)
        .agent(ProbeAgent())
        .bridge()
    )
    bridge.observe_step(step=1, metrics={"loss": 1.0}, optimization={"learning_rate": 0.1})
    bridge.observe_step(step=2, metrics={"loss": 1.0}, optimization={"learning_rate": 0.05})
    bridge.finish()

    manifest = bridge.artifact_manifest()
    audit = manifest["governance_audit"]
    assert audit["policy_configured"] is True
    assert audit["executed_actions"] == 1
    assert audit["blocked_interventions"] == 2
    assert audit["action_counts"] == {"adjust_learning_rate": 1}
    assert any("above maximum 0.2" in reason for reason in audit["blocked_reasons"])


def test_experiment_track_emits_control_plane_metrics_and_reports_to_wandb_and_swanlab(monkeypatch) -> None:
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from wetrain import AdaptiveLRAgent

    wandb_run = MagicMock()
    fake_wandb = SimpleNamespace(
        init=MagicMock(return_value=wandb_run),
        Table=lambda columns, data: {"columns": columns, "data": data},
        Image=lambda img, caption=None: img,
        Histogram=lambda vals, num_bins=64: vals,
    )
    fake_swanlab = SimpleNamespace(
        init=MagicMock(return_value=MagicMock()),
        log=MagicMock(),
        finish=MagicMock(),
        Text=lambda text: text,
        Image=lambda img: img,
    )
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)

    bridge = (
        Experiment("tracked-control-plane")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=6)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=1e-4, max_lr=0.2))
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=1e-3))
        .track(wandb={"project": "wt-test"}, swanlab={"project": "wt-test"}, log_control_plane=True)
        .bridge()
    )
    for step in range(1, 5):
        bridge.observe_step(step=step, metrics={"loss": 1.0}, optimization={"learning_rate": bridge.learning_rate() or 0.1})
    bridge.finish()

    wandb_logged_keys = {k for call in wandb_run.log.call_args_list for k in call[0][0]}
    assert "control/interventions_total" in wandb_logged_keys
    assert "control/final_interventions_total" in wandb_logged_keys
    assert "control_plane/governance_audit" in wandb_logged_keys
    assert "control_plane/interventions" in wandb_logged_keys

    swan_logged_keys = {k for call in fake_swanlab.log.call_args_list for k in call[0][0]}
    assert "control/interventions_total" in swan_logged_keys
    assert "control_plane/governance_audit" in swan_logged_keys
    assert "control_plane/interventions" in swan_logged_keys
    audit_calls = [
        call[0][0]["control_plane/governance_audit"]
        for call in fake_swanlab.log.call_args_list
        if "control_plane/governance_audit" in call[0][0]
    ]
    assert audit_calls and "| field | value |" in audit_calls[0]
    wandb_run.finish.assert_called_once()
    fake_swanlab.finish.assert_called_once()
