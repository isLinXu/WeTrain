"""Behavioral regressions for the November control-plane audit."""
from threading import Event, RLock
from types import SimpleNamespace

import pytest

from wetrain import (
    AgentDecision,
    AgentOrchestrator,
    AgentRuntimeServices,
    AgentSnapshot,
    BaseAgent,
    CheckpointManager,
    EntropyCollapseAgent,
    EventLog,
    GenericTrainingBridge,
    Goal,
    Graph,
    GraphNode,
    InterventionPolicy,
    InterventionRule,
    MutationHandler,
    RollbackGuard,
    RollbackPolicy,
    Runtime,
    SharedAgentBus,
    SharedPhaseAwareLRAgent,
    SharedTopic,
    StageMachineAgent,
    TrainingState,
)
from wetrain.agents.training import RecoveryAgent
from wetrain.core.callback import Callback, CallbackList
from wetrain.orchestration.async_agent import AsyncAgentConfig, AsyncAgentOutcome, AsyncAgentWorker


def graph(floor=0.0):
    return Graph().add_node(GraphNode("optimizer", "optimizer", {"learning_rate": 0.1, "min_lr": floor}))


def services(floor=0.0, backend=None):
    g = graph(floor)
    s = TrainingState(step=1, status="running", learning_rate=0.1,
                      metrics={"loss": 1.0, "entropy": 0.001}, optimization={"entropy_coefficient": 0.09})
    m = MutationHandler(g, s, backend)
    return AgentRuntimeServices(g, s, Goal(), EventLog(), m, RollbackGuard(policy=RollbackPolicy()), m.learning_rate)


class SetLR(BaseAgent):
    name = "test-lr"

    def decide(self, g, s):
        if s.status == "running":
            return AgentDecision("adjust_learning_rate", "test", {"learning_rate": s.learning_rate / 2})

    def apply(self, g, mutations, decision):
        mutations.set_learning_rate(decision.payload["learning_rate"])


def test_compound_decision_obeys_every_resource_budget_and_compensates():
    s = services()
    policy = InterventionPolicy.rl_stability(max_lr=1.0, max_entropy_coeff=0.1, cooldown_steps=0)
    policy.rules["adjust_entropy_coefficient"].max_calls = 0
    orch = AgentOrchestrator(intervention_policy=policy)
    orch.handle_agents_coordinated([EntropyCollapseAgent(boost_entropy_coeff=True, entropy_coeff_boost=0.1)], s)
    assert s.state.optimization["entropy_coefficient"] == 0.09
    assert s.state.learning_rate == 0.1
    assert orch.intervention_tracker.counts == {}
    assert s.mutations.results == []


def test_compound_decision_charges_both_resources():
    s = services()
    orch = AgentOrchestrator(intervention_policy=InterventionPolicy.rl_stability(max_lr=1.0, cooldown_steps=0))
    orch.handle_agents_coordinated([EntropyCollapseAgent(boost_entropy_coeff=True, entropy_coeff_boost=0.1)], s)
    assert orch.intervention_tracker.counts == {"adjust_learning_rate": 1, "adjust_entropy_coefficient": 1}
    assert len(s.mutations.results) == 2


def test_governor_checks_effective_lr_after_floor():
    s = services(floor=0.05)
    orch = AgentOrchestrator(intervention_policy=InterventionPolicy.learning_rate(max_lr=0.03))
    assert not orch.apply_agent_decision(SetLR(), AgentDecision("adjust_learning_rate", "test", {"learning_rate": 0.02}), s)
    assert s.state.learning_rate == 0.1
    assert orch.intervention_tracker.counts == {}


def test_failed_apply_compensates_backend_graph_state_and_journal():
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}, {"lr": 0.01}])
    s = services(backend=SimpleNamespace(components=SimpleNamespace(optimizer=optimizer)))
    class Partial(SetLR):
        def apply(self, g, mutations, decision):
            super().apply(g, mutations, decision)
            raise RuntimeError("after mutation")
    orch = AgentOrchestrator(intervention_policy=InterventionPolicy.learning_rate(max_calls=1))
    for value in (0.02, 0.03):
        assert not orch.apply_agent_decision(Partial(), AgentDecision("adjust_learning_rate", "test", {"learning_rate": value}), s)
        assert [group["lr"] for group in optimizer.param_groups] == [0.1, 0.01]
        assert s.state.learning_rate == s.mutations.learning_rate() == 0.1
    assert orch.intervention_tracker.counts == {}
    assert not s.rollback_guard.pending
    assert not s.mutations.results


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_intervention_is_rejected(value):
    s = services()
    orch = AgentOrchestrator(intervention_policy=InterventionPolicy.rl_stability(min_entropy_coeff=0.05))
    agent = EntropyCollapseAgent(reduce_lr=False, boost_entropy_coeff=True)
    assert not orch.apply_agent_decision(agent, AgentDecision("adjust_entropy_coefficient", "test", {"entropy_coefficient": value}), s)
    assert s.state.optimization["entropy_coefficient"] == 0.09


def test_shared_snapshots_are_deeply_immutable_and_exports_detached():
    bus = SharedAgentBus()
    bus.begin_step(1)
    bus.publish(AgentSnapshot.from_payload(agent_name="governor", topic=SharedTopic.GOVERNANCE, step=1,
                payload={"action_counts": {"lr": 1}, "last_steps": {}, "action_budgets": {}}))
    snapshot = bus.as_readonly().get(SharedTopic.GOVERNANCE)
    with pytest.raises(TypeError):
        snapshot.payload["action_counts"]["lr"] = 999
    exported = bus.as_readonly().view()
    exported[SharedTopic.GOVERNANCE]["governor"]["payload"]["action_counts"]["lr"] = 999
    assert snapshot.payload["action_counts"]["lr"] == 1


def test_blocked_async_action_is_not_logged_as_applied():
    s = services()
    orch = AgentOrchestrator(intervention_policy=InterventionPolicy.learning_rate(max_calls=0))
    agent = SetLR()
    outcome = AsyncAgentOutcome(agent=agent, agent_name=agent.name, observed_step=1, latency_seconds=0,
                                timeline_id=s.state.timeline_id,
                                decision=AgentDecision("adjust_learning_rate", "test", {"learning_rate": 0.02}))
    orch.handle_async_outcomes([outcome], SimpleNamespace(lock_for=lambda _: RLock()), s)
    assert not any(event.kind == "agent_async_decision" for event in s.event_log.events)


def test_async_shared_state_is_published_before_any_decide():
    s = services()
    consumer = SharedPhaseAwareLRAgent(allowed_phases=("plateau_watch",), min_stall_steps=0)
    done = Event()
    class Sentinel(BaseAgent):
        def decide(self, graph, state):
            done.set()
    worker = AsyncAgentWorker([consumer, StageMachineAgent(warmup_steps=0, plateau_patience=100), Sentinel()], AsyncAgentConfig())
    worker.start()
    try:
        worker.submit(s.graph, s.state)
        assert done.wait(3)
    finally:
        worker.stop(wait=True)
    outcomes = worker.drain()
    assert any(item.agent is consumer and item.decision is not None for item in outcomes)
    assert not any(item.exception for item in outcomes)


def watched():
    s = services()
    s.rollback_guard.policy.window_steps = 1
    d = AgentDecision("adjust_learning_rate", "test", {"learning_rate": 0.5})
    snapshot = s.rollback_guard.snapshot_before(d, s.graph, s.state)
    s.mutations.set_learning_rate(0.5)
    s.rollback_guard.track(SetLR(), d, s.graph, s.state, s.goal, s.event_log, snapshot=snapshot)
    s.state.step = 3
    s.state.metrics["loss"] = 2.0
    return s


def test_failed_rollback_keeps_live_state():
    s = watched()
    class BrokenOptimizer:
        @property
        def param_groups(self):
            raise RuntimeError("unavailable")
    s.mutations.backend = SimpleNamespace(components=SimpleNamespace(optimizer=BrokenOptimizer()))
    assert not s.rollback_guard.review(s.graph, s.state, s.goal, s.mutations, s.event_log)
    assert (s.state.step, s.state.metric("loss"), s.mutations.learning_rate()) == (3, 2.0, 0.5)
    assert "rollback_restore_error" in s.state.diagnostics


def test_nan_observation_rolls_back_instead_of_clearing_watch():
    s = watched()
    s.state.metrics["loss"] = float("nan")
    assert s.rollback_guard.review(s.graph, s.state, s.goal, s.mutations, s.event_log)
    assert s.mutations.learning_rate() == 0.1


def test_checkpoint_order_across_filename_width_and_zero_retention(tmp_path):
    manager = CheckpointManager(tmp_path)
    for step in (99999, 100000):
        manager.save(step, {"state": {"step": step}})
    assert manager.load_latest()["state"]["step"] == 100000
    assert manager.list_steps() == [99999, 100000]
    manager.prune_keep_last(1)
    assert manager.list_steps() == [100000]
    manager.prune_keep_last(0)
    assert not manager.list_steps()


def test_resume_retains_budget_and_cooldown(tmp_path):
    policy = InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=100)
    manager = CheckpointManager(tmp_path)
    first = Runtime(lambda _: {"metrics": {"loss": 1.0}}, graph(), Goal(max_steps=2), checkpoint_manager=manager, intervention_policy=policy)
    first.run([SetLR()])
    second = Runtime(lambda _: {"metrics": {"loss": 1.0}}, graph(), Goal(max_steps=3), checkpoint_manager=manager, intervention_policy=policy)
    second.restore_latest_checkpoint()
    assert second.intervention_tracker.to_dict() == first.intervention_tracker.to_dict()
    second.run([SetLR()])
    assert second.learning_rate() == first.learning_rate() == 0.05


def test_recovery_retries_failed_step_without_skipping(tmp_path):
    calls, updates = [], []
    def step(ctx):
        calls.append(ctx.state.step)
        if ctx.state.step == 2 and calls.count(2) == 1:
            raise RuntimeError("transient")
        updates.append(ctx.state.step)
        return {"metrics": {"loss": 1.0}}
    runtime = Runtime(
        step, graph(), Goal(max_steps=3), checkpoint_manager=CheckpointManager(tmp_path),
        intervention_policy=InterventionPolicy(rules={
            "restore_checkpoint": InterventionRule(max_calls=5),
        }),
    )
    runtime.run([RecoveryAgent()])
    assert calls == [1, 2, 2, 3]
    assert updates == [1, 2, 3]


def test_recovery_is_bounded_for_persistent_failure(tmp_path):
    calls = []
    def step(ctx):
        calls.append(ctx.state.step)
        if ctx.state.step == 2:
            raise RuntimeError("persistent")
        return {"metrics": {"loss": 1.0}}
    runtime = Runtime(
        step, graph(), Goal(max_steps=3), checkpoint_manager=CheckpointManager(tmp_path),
        intervention_policy=InterventionPolicy(rules={
            "restore_checkpoint": InterventionRule(max_calls=5),
        }),
    )
    runtime.run([RecoveryAgent()])
    assert runtime.state.status == "failed"
    assert calls == [1, 2, 2, 2, 2]


@pytest.mark.parametrize("target", [None, 1.0])
def test_train_end_is_emitted_once_for_all_normal_exit_paths(target):
    hooks = []
    class Probe(Callback):
        def on_train_end(self, ctx):
            hooks.append(ctx.state.status)
    runtime = Runtime(lambda _: {"metrics": {"loss": 1.0}}, graph(), Goal(target=target, max_steps=1), callbacks=CallbackList([Probe()]))
    runtime.run()
    assert hooks == ["max_steps_reached" if target is None else "goal_reached"]


@pytest.mark.parametrize("status", ["stopped_by_operator", "max_steps_reached", "failed"])
def test_bridge_stop_latches_across_observations(status):
    bridge = GenericTrainingBridge("stop", graph(), Goal(max_steps=100))
    bridge.state.status = status
    result = bridge.observe_step(step=1, metrics={"loss": 1.0}, save_checkpoint=False)
    assert result.should_stop and bridge.state.status == status
    assert bridge.observe_step(step=2, metrics={"loss": 1.0}, save_checkpoint=False).should_stop


def test_unsupported_backend_failure_requires_recovery():
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    class Backend:
        components = SimpleNamespace(optimizer=optimizer)
        changed = False
        def freeze_modules(self, names):
            self.changed = True
            raise RuntimeError("backend failed after freezing")
    backend = Backend()
    s = services(backend=backend)
    class Freeze(BaseAgent):
        def apply(self, graph, mutations, decision):
            mutations.freeze_modules(["encoder"])
    orch = AgentOrchestrator(intervention_policy=InterventionPolicy(rules={
        "freeze_modules": InterventionRule(max_calls=1),
    }))
    assert not orch.apply_agent_decision(Freeze(), AgentDecision("freeze_modules", "test", {}), s)
    assert backend.changed
    assert s.state.status == "failed"
    assert s.state.diagnostics["mutation_recovery_required"]
    assert orch.intervention_tracker.counts == {"freeze_modules": 1}
    # Other already-selected intents must not write after this failure.
    assert not orch.apply_agent_decision(SetLR(), AgentDecision("adjust_learning_rate", "test", {"learning_rate": 0.02}), s)
    assert optimizer.param_groups[0]["lr"] == s.state.learning_rate == 0.1


def test_in_process_restore_does_not_refund_consumed_budget():
    runtime = Runtime(lambda _: {}, graph(), Goal())
    payload = runtime.snapshot()
    runtime.intervention_tracker.record("adjust_learning_rate", 5)
    runtime.restore_from_payload(payload)
    assert runtime.intervention_tracker.to_dict() == {
        "counts": {"adjust_learning_rate": 1}, "last_steps": {"adjust_learning_rate": 5},
    }


def test_agent_early_stop_emits_train_end_once():
    from wetrain import EarlyStoppingAgent
    hooks = []
    class Probe(Callback):
        def on_train_end(self, ctx):
            hooks.append(ctx.state.step)
    runtime = Runtime(lambda _: {"metrics": {"loss": 1.0}}, graph(), Goal(max_steps=10), callbacks=CallbackList([Probe()]))
    runtime.run([EarlyStoppingAgent(patience=1)])
    assert runtime.state.diagnostics["early_stopped"]
    assert hooks == [2]
