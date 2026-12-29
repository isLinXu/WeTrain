"""Fault injection at checkpoint publication and recovery boundaries."""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest

import wetrain.memory._atomic_io as _atomic_io
from wetrain import Experiment
from wetrain.core.goal import Goal
from wetrain.core.graph import Graph, GraphNode
from wetrain.core.runtime import Runtime
from wetrain.memory.checkpoint import CheckpointManager
from wetrain.memory.storage import LocalStorageBackend


@pytest.mark.parametrize("kind", ["json", "weights", "storage"])
@pytest.mark.parametrize("failure", ["fsync", "replace"])
def test_failed_publication_preserves_previous_file(tmp_path, monkeypatch, kind, failure):
    manager = CheckpointManager(tmp_path)
    storage = LocalStorageBackend(tmp_path)
    def save(data):
        if kind == "json":
            return manager.save(1, {"value": data.decode()})
        if kind == "weights":
            return manager.save_weights_bytes(1, data)
        return storage.save("nested/item", data)

    def load():
        if kind == "json":
            return manager.load_step(1)["value"].encode()
        if kind == "weights":
            return manager.load_weights_bytes(1)
        return storage.load("nested/item")
    save(b"old")
    previous_files = {p for p in tmp_path.rglob("*") if p.is_file()}

    def fail(*args):
        assert load() == b"old"
        # In-flight files must not be discoverable as storage records.
        assert all(".wetrain-" not in key for key in storage.list_keys())
        raise OSError("injected publication failure")

    with monkeypatch.context() as patch:
        patch.setattr(_atomic_io.os, failure, fail)
        with pytest.raises(OSError, match="publication failure"):
            save(b"new")
    assert load() == b"old"
    assert {p for p in tmp_path.rglob("*") if p.is_file()} == previous_files
    save(b"new")
    assert load() == b"new"


def _runtime(tmp_path):
    return Runtime(
        step_fn=lambda ctx: {"metrics": {"loss": 1.0}},
        graph=Graph().add_node(GraphNode("optimizer", "optimizer", {"learning_rate": 0.1})),
        goal=Goal(primary_metric="loss", direction="min", target=0.0, max_steps=10),
        checkpoint_manager=CheckpointManager(tmp_path),
    )


def _payload(runtime):
    payload = deepcopy(runtime.snapshot())
    payload["state"]["step"] = 4
    payload["state"]["metrics"] = {"loss": 0.4}
    payload["graph"]["optimizer"]["config"]["learning_rate"] = 0.02
    payload["control_state"]["interventions"] = {"counts": {"set_learning_rate": 2}, "last_steps": {}}
    return payload


@pytest.mark.parametrize("corruption", ["history", "graph", "schema", "tracker", "count", "step"])
def test_invalid_payload_does_not_publish_partial_state(tmp_path, corruption):
    runtime = _runtime(tmp_path)
    original = deepcopy(runtime.snapshot())
    payload = _payload(runtime)
    if corruption == "history":
        payload["state"]["history"] = {"loss": [[1, "not-numeric"]]}
    elif corruption == "graph":
        payload["graph"]["optimizer"]["config"] = 3
    elif corruption == "schema":
        payload["control_state"]["schema_version"] = 2
    elif corruption == "tracker":
        payload["control_state"]["interventions"] = []
    elif corruption == "count":
        payload["control_state"]["interventions"]["counts"]["set_learning_rate"] = -1
    else:
        payload["state"]["step"] = 1.5
    with pytest.raises((TypeError, ValueError)):
        runtime.restore_from_payload(payload)
    assert runtime.snapshot() == original
    assert not runtime.resumed


class _Backend:
    fail = False
    loaded = False

    def load_weights_bytes(self, data):
        self.loaded = True
        if self.fail:
            raise RuntimeError("optimizer incompatible after model load")


def test_missing_weights_leave_live_state_untouched(tmp_path):
    runtime = _runtime(tmp_path)
    runtime.backend = _Backend()
    before = deepcopy(runtime.snapshot())
    payload = _payload(runtime)
    payload["torch_weights"] = "sidecar"
    with pytest.raises(ValueError, match="weights sidecar missing"):
        runtime.restore_from_payload(payload)
    assert runtime.snapshot() == before
    assert not runtime.backend.loaded
    assert not runtime.resumed


def test_loader_failure_requires_native_recovery_and_preserves_control_references(tmp_path):
    runtime = _runtime(tmp_path)
    runtime.backend = _Backend()
    runtime.backend.fail = True
    payload = _payload(runtime)
    payload["torch_weights"] = "sidecar"
    runtime.checkpoint_manager.save_weights_bytes(4, b"weights")
    state, graph, tracker = runtime.state, runtime.graph, runtime.intervention_tracker
    before_graph = deepcopy(graph.snapshot())
    with pytest.raises(RuntimeError, match="optimizer incompatible"):
        runtime.restore_from_payload(payload)
    assert state.step == 0 and graph.snapshot() == before_graph
    assert tracker.counts == {}
    assert state.status == "failed"
    assert state.diagnostics["mutation_recovery_required"]
    assert not runtime.resumed
    with pytest.raises(RuntimeError, match="restore native weights"):
        runtime.run()
    with pytest.raises(RuntimeError, match="restore native weights"):
        runtime.save_checkpoint()
    assert runtime.checkpoint_manager.load_step(0) is None
    with pytest.raises(ValueError, match="native weights must be restored"):
        runtime.restore_from_payload({"state": {"step": 4}})

    runtime.backend.fail = False
    assert runtime.restore_from_payload(payload)
    assert runtime.state is state and runtime.graph is graph and runtime.intervention_tracker is tracker
    assert state.step == 4 and state.status == "running"
    assert not state.diagnostics.get("mutation_recovery_required")
    assert graph.get("optimizer").config["learning_rate"] == 0.02
    assert tracker.counts["adjust_learning_rate"] == 2
    # Caller-owned payloads cannot mutate restored nested state or graph.
    payload["graph"]["optimizer"]["config"]["learning_rate"] = 99
    assert graph.get("optimizer").config["learning_rate"] == 0.02


def test_bridge_refuses_observation_after_weight_loader_failure(tmp_path):
    bridge = Experiment("restore-failure").bridge()
    bridge.checkpoint_manager = CheckpointManager(tmp_path)
    bridge.backend = _Backend()
    bridge.backend.fail = True
    bridge.checkpoint_manager.save_weights_bytes(1, b"weights")
    with pytest.raises(RuntimeError, match="optimizer incompatible"):
        bridge.restore_from_payload({"state": {"step": 1}, "torch_weights": "sidecar"})
    with pytest.raises(RuntimeError, match="restore native weights"):
        bridge.observe_step(metrics={"loss": 0.1}, step=2)
    assert bridge.state.step == 0


def test_distributed_checkpoint_publication_requires_coordinator(tmp_path):
    runtime = _runtime(tmp_path)
    calls = []

    class DistributedBackend:
        execution = SimpleNamespace(rank=0)

        def _distributed_active(self) -> bool:
            return True

        def checkpoint_ready(self) -> bool:
            calls.append("readiness")
            return True

        def export_checkpoint_weights(self) -> bytes:
            calls.append("export")
            return b"weights"

    with pytest.raises(RuntimeError, match="DistributedCheckpointCoordinator"):
        runtime._save_checkpoint_payload(DistributedBackend())

    assert runtime.checkpoint_manager is not None
    assert runtime.checkpoint_manager.list_steps() == []
    assert calls == []
