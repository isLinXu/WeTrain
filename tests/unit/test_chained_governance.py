"""Chains preserve commands and govern each effect through the normal executor."""
from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from wetrain import (
    AgentDecision,
    BaseAgent,
    EarlyStoppingAgent,
    Experiment,
    HumanSupervisor,
    InterventionPolicy,
    InterventionRule,
)
from wetrain.governance.sandbox import AgentSandbox
from wetrain.orchestration.composite import ChainedAgent, CompositeAgent


class Action(BaseAgent):
    def __init__(self, action="adjust_learning_rate", value=0.05, step=1, fail=False):
        self.name = f"{action}-{value}"
        self.action, self.value, self.step, self.fail = action, value, step, fail
        self.applied = []

    def decide(self, graph, state):
        if state.step != self.step:
            return None
        return AgentDecision(self.action, "child command", {"learning_rate": self.value})

    def apply(self, graph, mutations, decision):
        if self.action == "adjust_learning_rate":
            mutations.set_learning_rate(decision.payload["learning_rate"])
        elif self.action == "stop_training":
            mutations.request_stop(decision.reason, status="stopped")
        self.applied.append(decision)
        if self.fail:
            raise RuntimeError("child failed after effect")


def bridge_for(tmp_path, agent, *, policy=None, supervisor=None):
    if policy is None:
        policy = InterventionPolicy.learning_rate(max_calls=10)
    bridge = (Experiment("chain-contract").artifacts(tmp_path).optimizer("sgd", learning_rate=0.1)
              .goal(max_steps=10).agent(agent).bridge())
    bridge.intervention_policy = policy
    bridge.supervisor = supervisor
    return bridge


@pytest.mark.parametrize("nesting", ["plain", "chain", "composite_chain", "chain_composite", "chain_chain"])
def test_builtin_stop_budget_survives_composition(tmp_path, nesting):
    agent = EarlyStoppingAgent(patience=1)
    if nesting == "chain":
        agent = ChainedAgent([agent])
    elif nesting == "composite_chain":
        agent = CompositeAgent([ChainedAgent([agent])])
    elif nesting == "chain_composite":
        agent = ChainedAgent([CompositeAgent([agent])])
    elif nesting == "chain_chain":
        agent = ChainedAgent([ChainedAgent([agent])])
    result = (Experiment(nesting).artifacts(tmp_path).optimizer("sgd", learning_rate=0.1)
              .goal(max_steps=5).agent(agent)
              .interventions(InterventionPolicy(rules={"stop_training": InterventionRule(max_calls=0)}))
              .runtime(lambda ctx: {"metrics": {"loss": 1.0}}).run())
    assert result.state.step == 5
    assert not result.state.diagnostics.get("early_stopped", False)
    assert not result.state.diagnostics.get("intervention_counts", {})


def test_same_action_children_share_budget_and_keep_success(tmp_path):
    children = [Action(value=0.05), Action(value=0.01)]
    bridge = bridge_for(tmp_path, ChainedAgent(children), policy=InterventionPolicy.learning_rate(max_calls=1))
    bridge.observe_step({"loss": 1.0}, step=1)
    assert bridge.state.learning_rate == 0.05
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    assert [len(child.applied) for child in children] == [1, 0]
    bridge.finish()


def test_chained_leaf_intent_conflicts_with_same_native_resource(tmp_path):
    chained_lr = Action(value=0.02)
    standalone_lr = Action(value=0.04)
    bridge = bridge_for(tmp_path, ChainedAgent([chained_lr]))
    bridge.agents.append(standalone_lr)

    bridge.observe_step({"loss": 1.0}, step=1)

    assert bridge.state.learning_rate == 0.02
    assert len(chained_lr.applied) == 1
    assert not standalone_lr.applied
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    conflicts = [event for event in bridge.event_log.events if event.kind == "agent_conflict"]
    assert len(conflicts) == 1
    assert conflicts[0].payload["resource"] == "optimizer.learning_rate"
    bridge.finish()


def test_blocked_stop_does_not_prevent_independent_lr(tmp_path):
    stop, lr = Action("stop_training"), Action()
    bridge = bridge_for(tmp_path, ChainedAgent([stop, lr]), policy=InterventionPolicy(
        rules={
            "stop_training": InterventionRule(max_calls=0),
            "adjust_learning_rate": InterventionRule(max_calls=10),
        },
    ))
    bridge.observe_step({"loss": 1.0}, step=1)
    assert bridge.state.status == "running"
    assert bridge.state.learning_rate == 0.05
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    assert not stop.applied
    bridge.finish()


def test_successful_stop_cancels_remaining_children(tmp_path):
    stop, lr = Action("stop_training"), Action()
    bridge = bridge_for(tmp_path, ChainedAgent([stop, lr]))
    result = bridge.observe_step({"loss": 1.0}, step=1)
    assert result.should_stop
    assert not lr.applied
    assert bridge.intervention_tracker.counts == {"stop_training": 1}
    cancelled = [event for event in bridge.event_log.events if event.kind == "agent_chain_cancelled"]
    assert cancelled[0].payload["cancelled"] == [{"action": "adjust_learning_rate", "execution_path": [1]}]
    bridge.finish()


@pytest.mark.parametrize("wrapper_approved", [False, True])
def test_supervisor_reviews_children_not_wrapper(tmp_path, wrapper_approved):
    supervisor = HumanSupervisor(auto_approve={"chained"} if wrapper_approved else set())
    bridge = bridge_for(tmp_path, ChainedAgent([Action(), Action("stop_training")]), supervisor=supervisor)
    bridge.observe_step({"loss": 1.0}, step=1)
    requests = list(supervisor.pending_reviews.values())
    assert [request.action for request in requests] == ["adjust_learning_rate", "stop_training"]
    assert [request.execution_path for request in requests] == [(0,), (1,)]
    assert bridge.state.status == "running"
    assert bridge.state.learning_rate == 0.1
    assert not bridge.intervention_tracker.counts
    bridge.finish()


def test_delayed_batch_snapshot_survives_later_decision_and_json(tmp_path):
    first, second = Action(step=1), Action("stop_training", step=2)
    chain = ChainedAgent([first, second])
    bridge = bridge_for(tmp_path, chain)
    bridge.state.step = 1
    old = chain.decide(bridge.graph, bridge.state)
    bridge.state.step = 2
    chain.decide(bridge.graph, bridge.state)
    restored = AgentDecision(**json.loads(json.dumps(asdict(old))))
    assert bridge.active_agent_orchestrator().apply_agent_decision(chain, restored, bridge.agent_services())
    assert bridge.state.learning_rate == 0.05
    assert not second.applied
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    bridge.finish()


def test_failure_rolls_back_only_failed_child(tmp_path):
    first, second = Action(value=0.05), Action(value=0.01, fail=True)
    bridge = bridge_for(tmp_path, ChainedAgent([first, second]))
    bridge.observe_step({"loss": 1.0}, step=1)
    assert bridge.state.learning_rate == 0.05
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    assert bridge.state.diagnostics["agent_errors"][-1]["phase"] == "apply"
    bridge.finish()


def test_failed_compensation_latches_failure_and_cancels_tail(tmp_path, monkeypatch):
    first, failing, tail = Action(value=0.05), Action(value=0.01, fail=True), Action("record_report")
    bridge = bridge_for(tmp_path, ChainedAgent([first, failing, tail]))

    def broken_restore(snapshot):
        raise RuntimeError("backend restore unavailable")

    monkeypatch.setattr(bridge.mutations, "restore_control", broken_restore)
    result = bridge.observe_step({"loss": 1.0}, step=1)
    assert result.should_stop
    assert bridge.state.status == "failed"
    assert bridge.state.diagnostics["mutation_recovery_required"]
    assert not tail.applied
    assert bridge.intervention_tracker.counts == {"adjust_learning_rate": 2}
    bridge.finish(run_agents=False)


def test_opaque_direct_apply_and_legacy_batch_are_rejected(tmp_path):
    child = Action()
    chain = ChainedAgent([child])
    bridge = bridge_for(tmp_path, chain)
    legacy = AgentDecision("chained", "old request", {"child_count": 1})
    with pytest.raises(ValueError, match="expanded and governed"):
        chain.apply(bridge.graph, bridge.agent_services().mutations, legacy)
    assert not bridge.active_agent_orchestrator().apply_agent_decision(chain, legacy, bridge.agent_services())
    assert not child.applied
    bridge.finish()


def test_invalid_later_path_rejects_whole_snapshot_before_first_effect(tmp_path):
    chain = ChainedAgent([Action(), Action(value=0.01)])
    bridge = bridge_for(tmp_path, chain)
    bridge.state.step = 1
    command = chain.decide(bridge.graph, bridge.state)
    command.payload["decisions"][1]["execution_path"] = [99]
    assert not bridge.active_agent_orchestrator().apply_agent_decision(chain, command, bridge.agent_services())
    assert bridge.state.learning_rate == 0.1
    assert not bridge.intervention_tracker.counts
    bridge.finish()


def test_sandbox_previews_child_governance(tmp_path):
    chain = ChainedAgent([Action("stop_training"), Action()])
    bridge = bridge_for(tmp_path, chain)
    preview = AgentSandbox(graph=bridge.graph, goal=bridge.goal, agents=[chain],
                           intervention_policy=InterventionPolicy(rules={
                               "stop_training": InterventionRule(max_calls=0),
                               "adjust_learning_rate": InterventionRule(max_calls=10),
                           }))
    result = preview.run([{"step": 1, "metrics": {"loss": 1.0}}])
    assert [(item.action, item.allowed) for item in result.actions] == [("stop_training", False), ("adjust_learning_rate", True)]
    assert preview.tracker.counts == {"adjust_learning_rate": 1}
    assert [item.execution_path for item in result.actions] == [(0,), (1,)]
    assert bridge.state.learning_rate == 0.1
    bridge.finish()


def test_terminal_chain_can_run_all_reporting_children(tmp_path):
    reports = [Action("record_report"), Action("persist_memory")]
    bridge = bridge_for(tmp_path, ChainedAgent(reports))
    bridge.state.step = 1
    bridge.finish()
    assert [len(child.applied) for child in reports] == [1, 1]
    assert bridge.intervention_tracker.counts == {"record_report": 1, "persist_memory": 1}
