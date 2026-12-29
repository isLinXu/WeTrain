from __future__ import annotations

from wetrain import AdaptiveLRAgent, Goal
from wetrain.core.graph import Graph, GraphNode
from wetrain.core.state import TrainingState
from wetrain.orchestration.async_agent import AsyncAgentConfig, AsyncAgentStats, AsyncAgentWorker


def _graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))


def _state(step: int) -> TrainingState:
    return TrainingState(step=step, status="running", metrics={"loss": 1.0}, learning_rate=0.1)


def test_stats_ratios_handle_zero_total() -> None:
    stats = AsyncAgentStats()
    assert stats.to_dict()["state_drop_ratio"] == 0.0
    assert stats.to_dict()["outcome_drop_ratio"] == 0.0


def test_submit_evicts_oldest_and_counts_dropped_state() -> None:
    worker = AsyncAgentWorker([], AsyncAgentConfig(enabled=True, max_pending_states=1))
    graph = _graph()

    first = worker.submit(graph, _state(1))
    assert first.accepted is True
    assert first.dropped_state is False

    # Queue is full (maxsize=1) and the worker thread is not running, so the
    # second submission must evict the first pending state.
    second = worker.submit(graph, _state(2))
    assert second.accepted is True
    assert second.dropped_state is True

    stats = worker.stats()
    assert stats.submitted_states == 2
    assert stats.dropped_states == 1
    assert stats.to_dict()["state_drop_ratio"] == 0.5


def test_submitted_states_only_counts_accepted() -> None:
    worker = AsyncAgentWorker([], AsyncAgentConfig(enabled=True, max_pending_states=2))
    graph = _graph()
    for step in range(1, 4):
        worker.submit(graph, _state(step))

    stats = worker.stats()
    # All three submissions are accepted; the third evicts the first.
    assert stats.submitted_states == 3
    assert stats.dropped_states == 1


def test_async_worker_passes_goal_to_goal_aware_agents() -> None:
    agent = AdaptiveLRAgent(
        patience=2,
        reduce_factor=0.5,
        min_delta=0.0,
        metric=None,
        direction=None,
        window=3,
    )
    state = TrainingState(
        step=3,
        status="running",
        metrics={"reward": 0.1},
        learning_rate=0.1,
        history={"reward": [(1, 0.3), (2, 0.2), (3, 0.1)]},
    )
    worker = AsyncAgentWorker([agent], AsyncAgentConfig())
    worker.start()
    try:
        assert worker.submit(_graph(), state, goal=Goal(primary_metric="reward", direction="max")).accepted
        worker.stop(wait=True)
    finally:
        worker.stop(wait=True)

    outcomes = worker.drain()
    assert len(outcomes) == 1
    assert outcomes[0].decision is not None
    assert outcomes[0].decision.payload["learning_rate"] == 0.05
    assert "reward trend" in outcomes[0].decision.reason
