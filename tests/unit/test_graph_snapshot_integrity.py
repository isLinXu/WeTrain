"""Full control-graph topology must survive copies, worker handoff and rollback."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

from dataclasses import asdict
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from wetrain import (
    AgentDecision,
    Goal,
    Graph,
    GraphEdge,
    GraphNode,
    InterventionPolicy,
    MutationHandler,
    RollbackPolicy,
    Runtime,
    TrainingState,
)
from wetrain.governance.rollback import clone_graph, snapshot_for_rollback
from wetrain.orchestration.async_agent import AsyncAgentConfig, AsyncAgentWorker, _clone_graph


def _graph():
    # Insertion order deliberately differs from dependency order.
    graph = Graph()
    for name in ("loss", "model", "optimizer", "dataset"):
        graph.add_node(GraphNode(name, name, {"labels": [name]}))
    graph.get("optimizer").config["learning_rate"] = 0.1
    for source, target, kind, weight in (
        ("optimizer", "model", "controls", 0.4),
        ("dataset", "model", "feeds", 2.0),
        ("model", "loss", "measures", 0.8),
    ):
        graph.add_edge(GraphEdge(source, target, kind, weight, {"owners": ["trainer"]}))
    return graph


def _edges(graph):
    return [asdict(edge) for edge in graph.edges]


def _assert_topology(graph):
    assert graph.dependents("optimizer") == ["model"]
    assert graph.dependencies("model") == ["optimizer", "dataset"]
    assert graph.transitive_dependents("optimizer") == ["loss", "model"]
    order = graph.topological_order()
    assert order.index("optimizer") < order.index("model") < order.index("loss")
    assert order.index("dataset") < order.index("model")
    # The index must point to the copied edge objects, not detached copies.
    assert graph.edges_for("optimizer")[0] is graph.edges[0]


@pytest.mark.parametrize("copy_graph", [Graph.clone, clone_graph, _clone_graph])
def test_all_copy_entrypoints_preserve_full_graph_and_nested_isolation(copy_graph):
    original = _graph()
    cloned = copy_graph(original)
    assert cloned.snapshot() == original.snapshot()
    assert _edges(cloned) == _edges(original)
    _assert_topology(cloned)
    for name in original.nodes:
        assert cloned.get(name) is not original.get(name)
    assert cloned.edges[0] is not original.edges[0]
    cloned.get("model").config["labels"].append("copy-only")
    cloned.edges[0].metadata["owners"].append("copy-only")
    cloned.edges[0].weight = 0.9
    original.get("optimizer").config["labels"].append("live-only")
    assert original.get("model").config["labels"] == ["model"]
    assert original.edges[0].metadata == {"owners": ["trainer"]}
    assert original.edges[0].weight == 0.4
    assert cloned.get("optimizer").config["labels"] == ["optimizer"]
    cloned.remove_edge("optimizer", "model")
    assert cloned.dependents("optimizer") == []
    assert len(cloned.edges) == 2
    _assert_topology(original)


@pytest.mark.parametrize("kind", ["empty", "disconnected", "parallel", "cycle", "self_loop"])
def test_clone_preserves_topology_including_non_dag_graphs(kind):
    graph = Graph()
    if kind != "empty":
        graph.add_node(GraphNode("b", "node")).add_node(GraphNode("a", "node"))
    if kind in {"parallel", "cycle"}:
        graph.add_edge(GraphEdge("a", "b", "first"))
        graph.add_edge(GraphEdge("a" if kind == "parallel" else "b", "b" if kind == "parallel" else "a", "second"))
    if kind == "self_loop":
        graph.add_edge(GraphEdge("a", "a", "self"))
    clone = graph.clone()
    assert _edges(clone) == _edges(graph)
    assert clone.snapshot() == graph.snapshot()
    if kind in {"cycle", "self_loop"}:
        with pytest.raises(ValueError, match="cycle"):
            clone.topological_order()
    else:
        assert clone.topological_order() == graph.topological_order()


def test_clone_preserves_internal_aliases_and_rebuilds_derived_indexes():
    graph = _graph()
    shared = {"values": [1]}
    graph.get("model").config["shared"] = shared
    graph.edges[0].metadata["shared"] = shared
    # Derived state is not copied as an independent source of topology.
    graph._outgoing.clear()
    graph._incoming.clear()
    cloned = graph.clone()
    _assert_topology(cloned)
    cloned_shared = cloned.get("model").config["shared"]
    assert cloned_shared is cloned.edges[0].metadata["shared"]
    assert cloned_shared is not shared
    cloned_shared["values"].append(2)
    assert shared == {"values": [1]}


def test_mutation_compensation_preserves_topology_and_shared_annotations():
    graph = _graph()
    shared = {"values": [1]}
    graph.get("model").config["shared"] = shared
    graph.edges[0].metadata["shared"] = shared
    handler = MutationHandler(graph, TrainingState(learning_rate=0.1))
    snapshot = handler.control_snapshot()
    graph.remove_edge("optimizer", "model")
    shared["values"].append(2)
    handler.set_learning_rate(0.05)
    handler.restore_control(snapshot)
    _assert_topology(graph)
    assert graph.get("model").config["shared"] == {"values": [1]}
    assert graph.get("model").config["shared"] is graph.edges[0].metadata["shared"]
    assert graph.get("optimizer").config["learning_rate"] == handler.state.learning_rate == 0.1


def test_mutation_compensation_restores_tensor_lr_value_and_identity():
    lr_tensor = torch.tensor(0.1)
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.tensor(1.0))], lr=lr_tensor)
    handler = MutationHandler(
        _graph(),
        TrainingState(learning_rate=0.1),
        backend=SimpleNamespace(components=SimpleNamespace(optimizer=optimizer)),
    )
    snapshot = handler.control_snapshot()

    lr_tensor.fill_(0.05)
    optimizer.param_groups[0]["lr"] = 0.025
    handler.restore_control(snapshot)

    assert optimizer.param_groups[0]["lr"] is lr_tensor
    assert lr_tensor.item() == pytest.approx(0.1)


class _LRAgent:
    name = "topology-aware-lr"

    def apply(self, graph, mutations, decision):
        mutations.set_learning_rate(decision.payload["learning_rate"])


def _runtime():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    runtime = Runtime(
        step_fn=lambda ctx: {}, graph=_graph(), goal=Goal(max_steps=10),
        state=TrainingState(step=1, status="running", learning_rate=0.1, metrics={"loss": 1.0}),
        backend=SimpleNamespace(components=SimpleNamespace(optimizer=optimizer)),
        intervention_policy=InterventionPolicy.learning_rate(max_calls=2, min_lr=1e-5, max_lr=1),
        rollback_policy=RollbackPolicy(window_steps=1),
    )
    return runtime, parameter, optimizer


def test_automatic_rollback_restores_full_graph_and_native_lr_before_next_update():
    runtime, parameter, optimizer = _runtime()
    original_edges = _edges(runtime.graph)
    graph_ref = runtime.graph
    assert runtime.active_agent_orchestrator().apply_agent_decision(
        _LRAgent(), AgentDecision("adjust_learning_rate", "explore", {"learning_rate": 0.05}),
        runtime.agent_services(),
    )
    assert optimizer.param_groups[0]["lr"] == 0.05
    snapshot = runtime.rollback_guard.pending[0].snapshot
    assert _edges(snapshot.graph) == original_edges
    runtime.graph.remove_edge("dataset", "model")
    runtime.graph.edges[0].metadata["owners"].append("after-intervention")
    runtime.state.step = 2
    runtime.state.metrics["loss"] = 2.0
    assert runtime.rollback_guard.review(runtime.graph, runtime.state, runtime.goal, runtime.mutations, runtime.event_log)
    assert runtime.graph is graph_ref
    assert _edges(runtime.graph) == original_edges
    _assert_topology(runtime.graph)
    assert optimizer.param_groups[0]["lr"] == runtime.state.learning_rate == 0.1
    (parameter ** 2).backward()
    optimizer.step()
    assert parameter.item() == pytest.approx(0.8)
    runtime.graph.edges[0].metadata["owners"].append("after-restore")
    assert _edges(snapshot.graph) == original_edges


def test_async_agent_observes_submission_topology_and_drives_native_update():
    runtime, parameter, optimizer = _runtime()
    started, release = Event(), Event()
    seen = {}

    class Agent(_LRAgent):
        def observe(self, state):
            pass

        def decide(self, graph, state):
            started.set()
            assert release.wait(5), "test did not release worker"
            seen["edges"] = _edges(graph)
            _assert_topology(graph)
            assert graph.get("model").config["labels"] == ["model"]
            # Mutating the captured copy must not affect the live graph.
            graph.edges[0].metadata["owners"].append("worker-only")
            graph.get("model").config["labels"].append("worker-only")
            return AgentDecision("adjust_learning_rate", "optimizer controls model", {"learning_rate": 0.05})

    expected_edges = _edges(runtime.graph)
    worker = AsyncAgentWorker([Agent()], AsyncAgentConfig())
    worker.start()
    try:
        assert worker.submit(runtime.graph, runtime.state).accepted
        assert started.wait(5), "worker did not start"
        runtime.graph.remove_edge("dataset", "model")
        runtime.graph.get("model").config["labels"].append("live-only")
        release.set()
        worker.stop(wait=True)
        outcomes = worker.drain()
        assert len(outcomes) == 1 and outcomes[0].exception is None
        assert seen["edges"] == expected_edges
        assert runtime.graph.edges[0].metadata == {"owners": ["trainer"]}
        assert runtime.graph.get("model").config["labels"] == ["model", "live-only"]
        runtime.active_agent_orchestrator().handle_async_outcomes(outcomes, worker, runtime.agent_services())
        assert optimizer.param_groups[0]["lr"] == runtime.state.learning_rate == 0.05
        (parameter ** 2).backward()
        optimizer.step()
        assert parameter.item() == pytest.approx(0.9)
    finally:
        release.set()
        worker.stop(wait=True)


class _Uncopyable:
    def __deepcopy__(self, memo):
        raise RuntimeError("edge metadata cannot be copied")


@pytest.mark.parametrize("surface", ["clone", "rollback_snapshot", "worker", "compensation"])
def test_uncopyable_edge_metadata_fails_before_publishing_a_snapshot(surface):
    graph = _graph()
    graph.edges[0].metadata["opaque"] = _Uncopyable()
    state = TrainingState(learning_rate=0.1)
    worker = AsyncAgentWorker([], AsyncAgentConfig())
    with pytest.raises(RuntimeError, match="edge metadata"):
        if surface == "clone":
            graph.clone()
        elif surface == "rollback_snapshot":
            snapshot_for_rollback(graph, state)
        elif surface == "worker":
            worker.submit(graph, state)
        else:
            MutationHandler(graph, state).control_snapshot()
    assert worker.stats().submitted_states == 0
    assert state.learning_rate == 0.1
    _assert_topology(graph)


def test_failed_rollback_graph_copy_does_not_publish_partial_nodes():
    runtime, _, optimizer = _runtime()
    assert runtime.active_agent_orchestrator().apply_agent_decision(
        _LRAgent(), AgentDecision("adjust_learning_rate", "explore", {"learning_rate": 0.05}),
        runtime.agent_services(),
    )
    pending = runtime.rollback_guard.pending[0]
    pending.snapshot.learning_rate = None
    pending.snapshot.graph.edges[0].metadata["opaque"] = _Uncopyable()
    before = runtime.graph.snapshot()
    before_edges = _edges(runtime.graph)
    assert not runtime.rollback_guard.restore(pending, runtime.graph, runtime.state, runtime.mutations)
    assert runtime.graph.snapshot() == before
    assert _edges(runtime.graph) == before_edges
    assert optimizer.param_groups[0]["lr"] == runtime.state.learning_rate == 0.05
    assert "edge metadata cannot be copied" in runtime.state.diagnostics["rollback_restore_error"]


def test_uncopyable_rollback_snapshot_rejects_intervention_before_native_mutation():
    runtime, _, optimizer = _runtime()
    runtime.graph.edges[0].metadata["opaque"] = _Uncopyable()
    assert not runtime.active_agent_orchestrator().apply_agent_decision(
        _LRAgent(), AgentDecision("adjust_learning_rate", "explore", {"learning_rate": 0.05}),
        runtime.agent_services(),
    )
    assert optimizer.param_groups[0]["lr"] == runtime.state.learning_rate == 0.1
    assert runtime.intervention_tracker.counts == {}
    assert runtime.rollback_guard.pending == []
    assert runtime.state.diagnostics["agent_errors"][-1]["phase"] == "snapshot"
    assert any(event.kind == "agent_error" for event in runtime.event_log.events)
