"""Old observations cannot authorize mutations after a control timeline changes."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from wetrain import (
    AgentDecision,
    BaseAgent,
    Experiment,
    Goal,
    Graph,
    GraphNode,
    HumanSupervisor,
    InterventionPolicy,
    LossSpikeRollbackAgent,
    MergeSameActionStrategy,
    RollbackPolicy,
    Runtime,
    RuntimeAgentCoordinator,
    TrainingState,
)
from wetrain.memory.checkpoint import CheckpointManager
from wetrain.orchestration.async_agent import AsyncAgentConfig, AsyncAgentWorker
from wetrain.orchestration.composite import ChainedAgent, CompositeAgent
from wetrain.orchestration.coordination import PriorityWinsStrategy


class LR(BaseAgent):
    def __init__(self, name="lr", value=0.001):
        self.name, self.value = name, value

    def decide(self, graph, state):
        return AgentDecision("adjust_learning_rate", "observed trajectory", {"learning_rate": self.value})

    def apply(self, graph, mutations, decision):
        mutations.set_learning_rate(decision.payload["learning_rate"])


def runtime_at_checkpoint(tmp_path, max_staleness=None, agent_coordinator=None):
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    runtime = Runtime(
        step_fn=lambda ctx: {},
        graph=Graph().add_node(GraphNode("optimizer", "optimizer", {"learning_rate": 0.1})),
        goal=Goal(max_steps=200), checkpoint_manager=CheckpointManager(tmp_path),
        state=TrainingState(step=10, status="running", learning_rate=0.1, metrics={"loss": 1.0}),
        backend=SimpleNamespace(components=SimpleNamespace(optimizer=optimizer)),
        intervention_policy=InterventionPolicy.learning_rate(max_calls=3).with_restore_checkpoint(max_calls=3),
        async_agent_config=AsyncAgentConfig(max_staleness=max_staleness),
        agent_coordinator=agent_coordinator or RuntimeAgentCoordinator(),
    )
    runtime.save_checkpoint()
    runtime.state.step = 100
    return runtime, parameter, optimizer


def collect(runtime, agents):
    done = Event()

    class Sentinel(BaseAgent):
        def decide(self, graph, state):
            done.set()

    worker = AsyncAgentWorker([*agents, Sentinel()], runtime.async_agent_config)
    worker.start()
    try:
        assert worker.submit(runtime.graph, runtime.state).accepted
        assert done.wait(5), "worker did not process the observation"
    finally:
        worker.stop(wait=True)
    return worker, worker.drain()


def test_async_checkpoint_requires_idle_worker_and_drained_outcomes(tmp_path):
    runtime, _, _ = runtime_at_checkpoint(tmp_path)
    started, release = Event(), Event()

    class Delayed(LR):
        def decide(self, graph, state):
            started.set()
            assert release.wait(5)
            return super().decide(graph, state)

    worker = AsyncAgentWorker([Delayed()], runtime.async_agent_config)
    worker.start()
    try:
        assert worker.submit(runtime.graph, runtime.state).accepted
        assert started.wait(5)
        assert not worker.checkpoint_safe()
        release.set()
        worker.stop(wait=True)
        assert not worker.checkpoint_safe()  # decision exists but has not been applied
        assert len(worker.drain()) == 1
        assert worker.checkpoint_safe()
    finally:
        release.set()
        worker.stop(wait=True)


def stale_reasons(runtime):
    return [event.payload["reason"] for event in runtime.event_log.events if event.kind == "agent_decision_stale"]


@pytest.mark.parametrize("max_staleness", [None, 0])
@pytest.mark.parametrize("current_step", [10, 100, 110])
def test_running_worker_result_is_rejected_after_restore_even_when_steps_catch_up(tmp_path, max_staleness, current_step):
    runtime, parameter, optimizer = runtime_at_checkpoint(tmp_path, max_staleness)
    started, release = Event(), Event()

    class Delayed(LR):
        def decide(self, graph, state):
            started.set()
            assert release.wait(5)
            return super().decide(graph, state)

    agent = Delayed()
    worker = AsyncAgentWorker([agent], runtime.async_agent_config)
    old_timeline = runtime.state.timeline_id
    worker.start()
    try:
        worker.submit(runtime.graph, runtime.state)
        assert started.wait(5)
        assert runtime.restore_latest_checkpoint()
        runtime.state.step = current_step
        release.set()
        worker.stop(wait=True)
        outcomes = worker.drain()
        assert len(outcomes) == 1 and outcomes[0].timeline_id == old_timeline
        runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, runtime.agent_services())
    finally:
        release.set()
        worker.stop(wait=True)
    assert stale_reasons(runtime) == ["timeline_changed"]
    assert runtime.intervention_tracker.counts == {}
    assert optimizer.param_groups[0]["lr"] == 0.1
    (parameter ** 2).backward()
    optimizer.step()
    assert parameter.item() == pytest.approx(0.8)
    # A new observation is usable immediately on the restored timeline.
    fresh, outcomes = collect(runtime, [LR(value=0.05)])
    runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, fresh, runtime.agent_services())
    assert optimizer.param_groups[0]["lr"] == 0.05
    optimizer.zero_grad()
    (parameter ** 2).backward()
    optimizer.step()
    assert parameter.item() == pytest.approx(0.72)


@pytest.mark.parametrize("mode", ["separate", "merged", "chain", "nested_chain"])
@pytest.mark.parametrize("max_staleness", [None, 0])
@pytest.mark.parametrize("execution", ["async", "sync", "primary"])
def test_restore_cancels_remaining_old_commands_in_the_same_batch(tmp_path, mode, max_staleness, execution):
    coordinator = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy()) if mode == "merged" else None
    runtime, _, optimizer = runtime_at_checkpoint(tmp_path, max_staleness, coordinator)
    runtime.state.history["loss"] = [(99, 1.0), (100, 10.0)]
    runtime.state.diagnostics["can_recover"] = True
    recovery, lr = LossSpikeRollbackAgent(spike_threshold=2), LR()
    agents = [recovery, lr]
    if mode == "merged":
        agents.append(LR("second-lr", 0.002))
    elif mode in {"chain", "nested_chain"}:
        chain = ChainedAgent(agents)
        agents = [CompositeAgent([ChainedAgent([chain])])] if mode == "nested_chain" else [chain]
    services = runtime.agent_services()
    broadcast = []
    if execution == "async":
        worker, outcomes = collect(runtime, agents)
        assert outcomes
        runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, services)
    else:
        if execution == "primary":
            # Deterministic transport double: verify only approved leaves cross
            # the wire. Real multi-process transport remains a separate gate.
            def send(decisions):
                broadcast.extend(decisions)
                return decisions
            services.decision_transport = SimpleNamespace(
                is_active=lambda: True, is_primary=lambda: True,
                broadcast_decisions=send, barrier=lambda: None,
            )
        runtime.active_agent_orchestrator().handle_agents_coordinated(agents, services)
    assert runtime.state.step == 10
    assert optimizer.param_groups[0]["lr"] == runtime.state.learning_rate == 0.1
    assert runtime.intervention_tracker.counts == {"restore_checkpoint": 1}
    assert stale_reasons(runtime) == ["timeline_changed"]
    if execution == "primary":
        assert [decision.action for decision in broadcast] == ["restore_checkpoint"]


@pytest.mark.parametrize("kind", ["future", "missing", "wrong", "old_error"])
@pytest.mark.parametrize("max_staleness", [None, 0])
def test_invalid_provenance_is_rejected_independently_of_age_budget(tmp_path, kind, max_staleness):
    runtime, _, optimizer = runtime_at_checkpoint(tmp_path, max_staleness)
    worker, outcomes = collect(runtime, [LR()])
    outcome = outcomes[0]
    if kind == "future":
        outcome.observed_step = 101
    elif kind == "missing":
        outcome.timeline_id = None
    elif kind == "wrong":
        outcome.timeline_id = "another-runtime"
    else:
        runtime.state.advance_timeline()
        outcome.exception, outcome.decision, outcome.phase = "old failure", None, "observe"
    runtime.active_agent_orchestrator().handle_async_outcomes([outcome], worker, runtime.agent_services())
    assert len(stale_reasons(runtime)) == 1
    assert not runtime.state.diagnostics.get("agent_errors")
    assert not runtime.intervention_tracker.counts
    assert optimizer.param_groups[0]["lr"] == 0.1


def test_merge_preserves_timeline_and_oldest_observation_step(tmp_path):
    runtime, _, optimizer = runtime_at_checkpoint(tmp_path, 5)
    runtime.agent_coordinator = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy())
    worker, outcomes = collect(runtime, [LR(value=0.02), LR("second", 0.04)])
    outcomes[1].observed_step = 96
    orch = runtime.active_agent_orchestrator()
    intents = [orch.intent_from_async_outcome(outcome, runtime.agent_services()) for outcome in outcomes]
    merged = orch.coordinator.coordinate(intents).selected[0]
    assert merged.timeline_id == runtime.state.timeline_id and merged.observed_step == 96
    orch.handle_async_outcomes(outcomes, worker, runtime.agent_services())
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.03)


def test_rollback_invalidates_worker_outcome_without_restoring_snapshot_identity(tmp_path):
    runtime, _, optimizer = runtime_at_checkpoint(tmp_path)
    runtime.rollback_policy = RollbackPolicy(window_steps=1)
    worker, outcomes = collect(runtime, [LR()])
    original_id = runtime.state.timeline_id
    assert runtime.active_agent_orchestrator().apply_agent_decision(
        LR(), AgentDecision("adjust_learning_rate", "trial", {"learning_rate": 0.05}), runtime.agent_services(),
    )
    runtime.state.step = 101
    runtime.state.metrics["loss"] = 2.0
    assert runtime.rollback_guard.review(runtime.graph, runtime.state, runtime.goal, runtime.mutations, runtime.event_log)
    assert runtime.state.timeline_id != original_id
    runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, runtime.agent_services())
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert stale_reasons(runtime) == ["timeline_changed"]


def test_control_compensation_cannot_resurrect_a_discarded_timeline(tmp_path):
    runtime, _, _ = runtime_at_checkpoint(tmp_path)
    snapshot = runtime.mutations.control_snapshot()
    old_id = runtime.state.timeline_id
    assert runtime.restore_latest_checkpoint()
    new_id = runtime.state.timeline_id
    runtime.mutations.restore_control(snapshot)
    assert runtime.state.timeline_id == new_id != old_id


def test_state_copy_preserves_provenance_but_new_state_and_restore_do_not(tmp_path):
    runtime, _, _ = runtime_at_checkpoint(tmp_path)
    original_id = runtime.state.timeline_id
    assert deepcopy(runtime.state).timeline_id == original_id
    assert TrainingState().timeline_id != original_id
    payload = runtime.snapshot()
    assert "timeline_id" not in payload["state"]
    payload["state"]["timeline_id"] = original_id  # Untrusted checkpoint field cannot restore provenance.
    assert runtime.restore_from_payload(payload)
    assert runtime.state.timeline_id != original_id


def test_invalid_restore_preflight_keeps_current_observations_valid(tmp_path):
    runtime, _, optimizer = runtime_at_checkpoint(tmp_path)
    worker, outcomes = collect(runtime, [LR()])
    payload = runtime.snapshot()
    payload["state"]["step"] = -1
    with pytest.raises(ValueError):
        runtime.restore_from_payload(payload)
    runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, runtime.agent_services())
    assert optimizer.param_groups[0]["lr"] == 0.001


@pytest.mark.parametrize("channel", ["step", "error"])
def test_foreign_explicit_rewind_changes_timeline(tmp_path, channel):
    bridge = Experiment("rewind").artifacts(tmp_path).optimizer("sgd", learning_rate=0.1).goal(max_steps=200).bridge()
    bridge.observe_step(step=100, metrics={"loss": 1.0}, run_agents=False)
    original_id = bridge.state.timeline_id
    if channel == "step":
        bridge.observe_step(step=10, metrics={"loss": 1.0}, run_agents=False)
    else:
        bridge.observe_error(RuntimeError("external rewind"), step=10, can_recover=False)
    assert bridge.state.timeline_id != original_id


def test_supervisor_restore_during_review_is_rechecked_before_native_write(tmp_path):
    runtime, _, optimizer = runtime_at_checkpoint(tmp_path)
    worker, outcomes = collect(runtime, [LR()])

    class RestoringSupervisor(HumanSupervisor):
        def review(self, agent_name, decision, **kwargs):
            assert runtime.restore_latest_checkpoint()
            return super().review(agent_name, decision, **kwargs)

    runtime.supervisor = RestoringSupervisor()
    runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, runtime.agent_services())
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert stale_reasons(runtime) == ["timeline_changed"]


def test_native_restore_failure_invalidates_outcomes_even_after_compensation(tmp_path, monkeypatch):
    runtime, parameter, optimizer = runtime_at_checkpoint(tmp_path)
    worker, outcomes = collect(runtime, [LR()])
    snapshot = runtime.mutations.control_snapshot()

    def partial_native_load():
        with torch.no_grad():
            parameter.fill_(2.0)
        raise RuntimeError("native restore failed after writing a weight")

    monkeypatch.setattr(runtime, "_prepare_torch_restore", lambda payload, restored_step: partial_native_load)
    with pytest.raises(RuntimeError, match="native restore failed"):
        runtime.restore_latest_checkpoint()
    with pytest.raises(RuntimeError, match="restore native weights"):
        runtime.mutations.restore_control(snapshot)
    runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, runtime.agent_services())
    assert parameter.item() == 2.0
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert stale_reasons(runtime) == ["timeline_changed"]


@pytest.mark.parametrize("phase", ["observe", "decide"])
def test_worker_errors_carry_original_snapshot_provenance(tmp_path, phase):
    runtime, _, _ = runtime_at_checkpoint(tmp_path)

    class Failing(BaseAgent):
        def observe(self, state):
            if phase == "observe":
                raise RuntimeError("observe failed")

        def decide(self, graph, state):
            raise RuntimeError("decide failed")

    worker, outcomes = collect(runtime, [Failing()])
    assert len(outcomes) == 1 and outcomes[0].timeline_id == runtime.state.timeline_id
    assert outcomes[0].phase == phase
    runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, runtime.agent_services())
    assert runtime.state.diagnostics["agent_errors"][-1]["phase"] == phase


def test_fresh_managed_run_cannot_accept_previous_run_outcomes(tmp_path):
    runtime, _, optimizer = runtime_at_checkpoint(tmp_path)
    worker, outcomes = collect(runtime, [LR()])
    runtime.goal.max_steps = 1
    runtime.run()
    runtime.state.step = 100
    runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, runtime.agent_services())
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert stale_reasons(runtime) == ["timeline_changed"]


@pytest.mark.parametrize("max_staleness", [None, 5])
def test_merged_observation_age_is_rechecked_after_acquiring_agent_lock(tmp_path, max_staleness):
    runtime, _, optimizer = runtime_at_checkpoint(tmp_path, max_staleness)
    runtime.agent_coordinator = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy())
    worker, outcomes = collect(runtime, [LR(value=0.02), LR("second", 0.04)])
    outcomes[1].observed_step = 96

    @contextmanager
    def lock_after_progress(agent):
        runtime.state.step = 102
        yield

    worker.lock_for = lock_after_progress
    runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, runtime.agent_services())
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.03 if max_staleness is None else 0.1)
    assert stale_reasons(runtime) == ([] if max_staleness is None else ["age_exceeded"])


def test_custom_coordination_must_preserve_observation_provenance(tmp_path):
    runtime, _, optimizer = runtime_at_checkpoint(tmp_path)

    class DropsProvenance(PriorityWinsStrategy):
        def resolve(self, resource, intents):
            resolution = super().resolve(resource, intents)
            resolution.selected = [replace(intent, timeline_id=None) for intent in resolution.selected]
            return resolution

    runtime.agent_coordinator = RuntimeAgentCoordinator(strategy=DropsProvenance())
    worker, outcomes = collect(runtime, [LR()])
    runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, runtime.agent_services())
    assert optimizer.param_groups[0]["lr"] == 0.1
    assert stale_reasons(runtime) == ["missing_timeline"]
