"""Versioned checkpoint topology preserves full edge semantics."""
from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import asdict

import pytest

from wetrain import Goal, Graph, GraphEdge, GraphNode, Runtime
from wetrain.memory.checkpoint import CheckpointManager


def _graph() -> Graph:
    graph = Graph()
    for name in ("dataset", "model", "loss", "optimizer"):
        graph.add_node(GraphNode(name, name, {"owner": [name]}))
    graph.add_edge(GraphEdge("optimizer", "model", "controls", 0.4, {"owner": "trainer"}))
    graph.add_edge(GraphEdge("dataset", "model", "feeds", 2.0, {"split": "train"}))
    graph.add_edge(GraphEdge("dataset", "model", "augments", 0.5, {"route": {"name": "aux"}}))
    graph.add_edge(GraphEdge("model", "loss", "measures", 0.8, {"metric": "loss"}))
    return graph


def _runtime(tmp_path, *, graph: Graph | None = None, backend=None) -> Runtime:
    return Runtime(
        step_fn=lambda ctx: {"metrics": {"loss": 1.0}},
        graph=graph or Graph(),
        goal=Goal(max_steps=4),
        checkpoint_manager=CheckpointManager(tmp_path),
        backend=backend,
    )


def test_checkpoint_json_round_trip_preserves_full_edges_and_parallel_order(tmp_path):
    source = _runtime(tmp_path / "source", graph=_graph())
    target = _runtime(tmp_path / "target")
    expected_edges = [asdict(edge) for edge in source.graph.edges]

    source.checkpoint_manager.save(0, source.snapshot())
    payload = source.checkpoint_manager.load_step(0)
    assert payload is not None
    assert payload["graph_state"] == {"schema_version": 1, "edges": expected_edges}
    assert target.restore_from_payload(payload)

    assert [asdict(edge) for edge in target.graph.edges] == expected_edges
    assert target.graph.snapshot() == source.graph.snapshot()
    assert target.graph.dependents("dataset") == ["model", "model"]
    assert target.graph.dependencies("model") == ["optimizer", "dataset", "dataset"]
    target.graph.edges[0].metadata["owner"] = "restored-only"
    assert source.graph.edges[0].metadata["owner"] == "trainer"


def test_legacy_checkpoint_migrates_adjacency_to_default_edges(tmp_path):
    source = _runtime(tmp_path / "source", graph=_graph())
    target = _runtime(tmp_path / "target")
    payload = deepcopy(source.snapshot())
    payload.pop("graph_state")

    assert target.restore_from_payload(payload)
    assert target.graph.edges == [
        GraphEdge("dataset", "model"),
        GraphEdge("dataset", "model"),
        GraphEdge("model", "loss"),
        GraphEdge("optimizer", "model"),
    ]
    # Resaving writes the new schema, so future recoveries no longer lose semantics.
    assert target.snapshot()["graph_state"]["schema_version"] == 1


def test_empty_versioned_graph_clears_live_graph_on_restore(tmp_path):
    source = _runtime(tmp_path / "source")
    target = _runtime(tmp_path / "target", graph=_graph())

    assert target.restore_from_payload(source.snapshot())
    assert target.graph.nodes == {}
    assert target.graph.edges == []
    assert target.graph._outgoing == target.graph._incoming == {}


@pytest.mark.parametrize("corruption", ["version", "endpoint", "weight", "metadata", "adjacency", "missing_graph"])
def test_invalid_graph_state_rejects_before_native_load_or_control_publication(tmp_path, corruption):
    class Backend:
        loads = 0

        def load_weights_bytes(self, data):
            self.loads += 1

    backend = Backend()
    runtime = _runtime(tmp_path, graph=_graph(), backend=backend)
    payload = deepcopy(runtime.snapshot())
    payload["torch_weights"] = "sidecar"
    if corruption == "version":
        payload["graph_state"]["schema_version"] = 2
    elif corruption == "endpoint":
        payload["graph_state"]["edges"][0]["target"] = "missing"
    elif corruption == "weight":
        payload["graph_state"]["edges"][0]["weight"] = float("nan")
    elif corruption == "metadata":
        payload["graph_state"]["edges"][0]["metadata"] = []
    elif corruption == "adjacency":
        payload["graph"]["optimizer"]["dependents"] = []
    else:
        payload["graph"] = None

    before = runtime.snapshot()
    with pytest.raises(ValueError, match="graph"):
        runtime.restore_from_payload(payload)
    assert backend.loads == 0
    assert runtime.snapshot() == before
    assert not runtime.resumed


def test_checkpoint_payload_remains_json_serializable(tmp_path):
    runtime = _runtime(tmp_path, graph=_graph())
    encoded = json.dumps(runtime.snapshot(), sort_keys=True)
    decoded = json.loads(encoded)
    restored = _runtime(tmp_path / "restored")
    assert restored.restore_from_payload(decoded)
    assert [asdict(edge) for edge in restored.graph.edges] == [asdict(edge) for edge in runtime.graph.edges]


def test_unserializable_edge_metadata_rejects_checkpoint_before_publication(tmp_path):
    graph = _graph()
    graph.edges[0].metadata["opaque"] = object()
    runtime = _runtime(tmp_path, graph=graph)

    with pytest.raises(TypeError):
        runtime.checkpoint_manager.save(0, runtime.snapshot())
    assert runtime.checkpoint_manager.list_steps() == []
