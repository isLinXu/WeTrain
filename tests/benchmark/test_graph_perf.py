"""Performance benchmarks for WeTrain core structures.

These tests establish baseline measurements for hot-path operations
that execute on every training step. Run with::

    pytest tests/benchmark/ --benchmark-only

"""

from __future__ import annotations

import pytest

from wetrain.core.graph import Graph, GraphEdge, GraphNode
from wetrain.core.state import StateHistoryConfig, TrainingState
from wetrain.orchestration.coordination import RuntimeAgentCoordinator, RuntimeAgentIntent, RuntimeBlackboard


class TestGraphBenchmarks:
    """Benchmark graph mutation and traversal operations."""

    def test_topological_order_small(self, benchmark):
        g = Graph()
        for i in range(10):
            g.add_node(GraphNode(name=f"n{i}", kind="model"))
        for i in range(9):
            g.add_edge(GraphEdge(source=f"n{i}", target=f"n{i+1}"))
        benchmark(g.topological_order)

    def test_topological_order_medium(self, benchmark):
        g = Graph()
        for i in range(100):
            g.add_node(GraphNode(name=f"n{i}", kind="model"))
        for i in range(99):
            g.add_edge(GraphEdge(source=f"n{i}", target=f"n{i+1}"))
        benchmark(g.topological_order)

    def test_transitive_dependents_medium(self, benchmark):
        g = Graph()
        for i in range(100):
            g.add_node(GraphNode(name=f"n{i}", kind="model"))
        for i in range(99):
            g.add_edge(GraphEdge(source=f"n{i}", target=f"n{i+1}"))
        benchmark(g.transitive_dependents, "n0")

    def test_snapshot_medium(self, benchmark):
        g = Graph()
        for i in range(100):
            g.add_node(GraphNode(name=f"n{i}", kind="model"))
        for i in range(99):
            g.add_edge(GraphEdge(source=f"n{i}", target=f"n{i+1}"))
        benchmark(g.snapshot)

    def test_dependents_linear_scan(self, benchmark):
        g = Graph()
        for i in range(100):
            g.add_node(GraphNode(name=f"n{i}", kind="model"))
        for i in range(99):
            g.add_edge(GraphEdge(source=f"n{i}", target=f"n{i+1}"))
        benchmark(g.dependents, "n50")


class TestStateBenchmarks:
    """Benchmark state history and query operations."""

    def test_record_history_small(self, benchmark):
        state = TrainingState()
        state.metrics["loss"] = 1.0
        state.optimization["lr"] = 0.01
        benchmark(state.record_history, step=1)

    def test_record_history_with_max_points(self, benchmark):
        state = TrainingState(history_config=StateHistoryConfig(max_points=100))
        state.metrics["loss"] = 1.0
        state.optimization["lr"] = 0.01
        benchmark(state.record_history, step=1)

    def test_query_history_mean(self, benchmark):
        state = TrainingState()
        for i in range(1, 101):
            state.metrics["loss"] = float(i)
            state.record_history(step=i)
        benchmark(state.query, "loss", aggregation="mean", window=10)

    def test_query_history_trend(self, benchmark):
        state = TrainingState()
        for i in range(1, 101):
            state.metrics["loss"] = float(i)
            state.record_history(step=i)
        benchmark(state.query, "loss", aggregation="trend", window=10)


class TestBlackboardBenchmarks:
    """Benchmark RuntimeBlackboard publish/trim/index operations."""

    def _make_intent(self, step: int, agent_name: str = "agent-a", action: str = "adjust_learning_rate", resource: str = "optimizer.learning_rate") -> RuntimeAgentIntent:
        return RuntimeAgentIntent(
            agent=None,
            agent_name=agent_name,
            action=action,
            reason="benchmark",
            payload={"lr": 0.01},
            step=step,
            decision=None,
            priority=0.7,
            resource=resource,
        )

    def test_publish_intent(self, benchmark):
        bb = RuntimeBlackboard()
        intent = self._make_intent(step=1)
        benchmark(bb.publish, intent)

    def test_publish_and_trim(self, benchmark):
        bb = RuntimeBlackboard(max_intents=10)

        def publish_n():
            for i in range(20):
                bb.publish(self._make_intent(step=i))

        benchmark(publish_n)

    def test_intents_for_resource(self, benchmark):
        bb = RuntimeBlackboard()
        for i in range(100):
            bb.publish(self._make_intent(step=i, resource="optimizer.learning_rate" if i % 2 == 0 else "model.parameters"))
        benchmark(bb.intents_for_resource, "optimizer.learning_rate")

    def test_intents_for_step(self, benchmark):
        bb = RuntimeBlackboard()
        for i in range(100):
            bb.publish(self._make_intent(step=i))
        benchmark(bb.intents_for_step, 50)

    def test_current_view(self, benchmark):
        bb = RuntimeBlackboard()
        for i in range(100):
            bb.publish(self._make_intent(step=i))
        benchmark(bb.current_view, 50)


class TestAgentCoordinationBenchmarks:
    """Benchmark agent coordination strategy resolution."""

    def _make_intents(self, n: int) -> list[RuntimeAgentIntent]:
        return [
            RuntimeAgentIntent(
                agent=None,
                agent_name=f"agent-{i}",
                action="adjust_learning_rate",
                reason="benchmark",
                payload={"learning_rate": 0.01 * i},
                step=1,
                decision=None,
                priority=0.5 + 0.01 * i,
                resource="optimizer.learning_rate",
            )
            for i in range(n)
        ]

    def test_coordinate_priority_wins_small(self, benchmark):
        coord = RuntimeAgentCoordinator()
        intents = self._make_intents(5)
        benchmark(coord.coordinate, intents)

    def test_coordinate_priority_wins_medium(self, benchmark):
        coord = RuntimeAgentCoordinator()
        intents = self._make_intents(50)
        benchmark(coord.coordinate, intents)

    def test_coordinate_merge_same_action(self, benchmark):
        from wetrain.orchestration.coordination import MergeSameActionStrategy
        coord = RuntimeAgentCoordinator(strategy=MergeSameActionStrategy())
        intents = self._make_intents(20)
        benchmark(coord.coordinate, intents)
