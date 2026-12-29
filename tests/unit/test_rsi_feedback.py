from __future__ import annotations

from types import SimpleNamespace

from wetrain import (
    AdaptiveLRAgent,
    EventLog,
    Goal,
    Graph,
    GraphNode,
    RollbackGuard,
    RollbackPolicy,
)
from wetrain.agents import AgentPolicyAdapter
from wetrain.core.state import TrainingState
from wetrain.governance.mutation_handler import MutationHandler
from wetrain.governance.rollback import PendingRollback, RollbackSnapshot
from wetrain.memory.outcome import MutationOutcome, OutcomeEvaluator


def _graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1, "name": "sgd"}))


def _state() -> TrainingState:
    state = TrainingState(step=3, metrics={"loss": 1.0}, learning_rate=0.1, status="running")
    for step, loss in ((1, 1.2), (2, 1.1), (3, 1.0)):
        state.step = step
        state.metrics["loss"] = loss
        state.record_history()
    state.step = 3
    state.metrics["loss"] = 1.0
    return state


def _decision() -> SimpleNamespace:
    return SimpleNamespace(action="adjust_learning_rate", reason="test", payload={"learning_rate": 0.05})


def test_rollback_guard_emits_improved_outcome_and_reflects() -> None:
    class Agent:
        name = "feedback-agent"

        def __init__(self) -> None:
            self.outcomes: list[MutationOutcome] = []

        def reflect(self, outcome: MutationOutcome) -> None:
            self.outcomes.append(outcome)

    graph = _graph()
    state = _state()
    log = EventLog()
    guard = RollbackGuard(policy=RollbackPolicy(window_steps=2))
    mutations = MutationHandler(graph, state)
    agent = Agent()
    decision = _decision()
    snapshot = guard.snapshot_before(decision, graph, state)
    mutations.set_learning_rate(0.05)
    guard.track(agent, decision, graph, state, Goal(primary_metric="loss", direction="min"), log, snapshot=snapshot)

    for step, loss in ((4, 0.85), (5, 0.70)):
        state.step = step
        state.metrics["loss"] = loss
        state.record_history()
    assert guard.review(graph, state, Goal(primary_metric="loss", direction="min"), mutations, log) is False

    assert agent.outcomes[0].category == "improved"
    assert agent.outcomes[0].causal_effect > 0
    assert state.diagnostics["latest_mutation_outcome"]["category"] == "improved"
    assert "mutation_outcome" in "\n".join(log.timeline())


def test_policy_adapter_becomes_more_conservative_after_harmful_outcome() -> None:
    agent = AdaptiveLRAgent(patience=3, reduce_factor=0.5)
    adapter = AgentPolicyAdapter(agent, learning_rate=0.1)
    agent.reflect(
        MutationOutcome(
            action="adjust_learning_rate",
            agent_name=agent.name,
            applied_step=1,
            evaluated_step=3,
            metric_before=1.0,
            metric_after=2.0,
            trend_before=0.0,
            trend_after=1.0,
            causal_effect=-1.0,
            confidence=1.0,
            category="harmful",
        )
    )

    assert agent.patience > 3
    assert agent.reduce_factor > 0.5
    assert adapter.updates


def test_policy_adapter_positive_reinforcement_and_knob_persistence() -> None:
    agent = AdaptiveLRAgent(patience=5, reduce_factor=0.5)
    adapter = AgentPolicyAdapter(agent, learning_rate=0.1)
    agent.reflect(
        MutationOutcome(
            action="adjust_learning_rate",
            agent_name=agent.name,
            applied_step=2,
            evaluated_step=5,
            metric_before=1.0,
            metric_after=0.5,
            trend_before=-0.05,
            trend_after=-0.25,
            causal_effect=0.2,
            confidence=0.9,
            category="improved",
        )
    )

    assert agent.patience == 4
    assert agent.reduce_factor < 0.5
    knobs = adapter.snapshot_knobs()
    assert knobs["patience"] == 4

    fresh_agent = AdaptiveLRAgent(patience=10, reduce_factor=0.8)
    fresh_adapter = AgentPolicyAdapter(fresh_agent, learning_rate=0.1)
    fresh_adapter.load_knobs(knobs)
    assert fresh_agent.patience == 4
    assert fresh_agent.reduce_factor == knobs["reduce_factor"]


def test_rollback_guard_emits_outcome_even_when_magnitude_guard_enabled() -> None:
    class Agent:
        name = "feedback-agent"

        def __init__(self) -> None:
            self.outcomes: list[MutationOutcome] = []

        def reflect(self, outcome: MutationOutcome) -> None:
            self.outcomes.append(outcome)

    graph = _graph()
    state = _state()
    log = EventLog()
    guard = RollbackGuard(policy=RollbackPolicy(window_steps=2, magnitude_guard_factor=10.0))
    mutations = MutationHandler(graph, state)
    agent = Agent()
    decision = _decision()
    snapshot = guard.snapshot_before(decision, graph, state)
    mutations.set_learning_rate(0.05)
    guard.track(agent, decision, graph, state, Goal(primary_metric="loss", direction="min"), log, snapshot=snapshot)

    for step, loss in ((4, 0.85), (5, 0.70)):
        state.step = step
        state.metrics["loss"] = loss
        state.record_history()
    assert guard.review(graph, state, Goal(primary_metric="loss", direction="min"), mutations, log) is False
    assert len(agent.outcomes) == 1
    assert agent.outcomes[0].category == "improved"
    assert "metric_cv" in (agent.outcomes[0].context or {})


def test_outcome_confidence_counts_the_shared_applied_step_once() -> None:
    snapshot_state = _state()
    snapshot_state.history["loss"] = [(1, 1.0), (2, 0.9), (3, 0.8)]
    snapshot = RollbackSnapshot(graph=_graph(), state=snapshot_state, learning_rate=0.1)
    pending = PendingRollback(
        agent_name="sample-count-agent",
        action="adjust_learning_rate",
        reason="sample count probe",
        payload={"learning_rate": 0.05},
        applied_step=3,
        deadline_step=4,
        metric="loss",
        baseline=0.8,
        snapshot=snapshot,
    )
    current = TrainingState(step=4, metrics={"loss": 0.6}, learning_rate=0.05, status="running")
    current.history["loss"] = [(3, 0.8), (4, 0.6)]

    outcome = OutcomeEvaluator(trend_window=2).evaluate(
        pending,
        0.6,
        current,
        direction="min",
    )

    assert outcome.sample_size_before == 2
    assert outcome.sample_size_after == 2
    assert outcome.timeline_id == current.timeline_id
    # Three unique steps inform the two slopes; step 3 is their shared anchor.
    assert outcome.confidence == 0.75
