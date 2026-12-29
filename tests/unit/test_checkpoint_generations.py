"""Publication boundaries for immutable checkpoint weight generations."""

from __future__ import annotations

from copy import deepcopy

import pytest

import wetrain.memory._atomic_io as _atomic_io
from wetrain.core.goal import Goal
from wetrain.core.graph import Graph
from wetrain.core.runtime import Runtime
from wetrain.memory.checkpoint import CheckpointManager
from wetrain.memory.storage import InMemoryStorageBackend, LocalStorageBackend


@pytest.fixture(params=["direct", "local", "memory"])
def manager(tmp_path, request):
    storage = None
    if request.param == "local":
        storage = LocalStorageBackend(tmp_path / "storage")
    elif request.param == "memory":
        storage = InMemoryStorageBackend()
    return CheckpointManager(tmp_path / "checkpoints", storage, "run")


def _save(manager, data=b"old", step=4):
    manager.save_with_weights(step, {"state": {"step": step}}, data)
    return manager.load_step(step)


def _replace_weights(manager, payload, data):
    path = manager.weights_path_for_reference(payload["state"]["step"], payload["torch_weights_ref"])
    if manager.storage is None:
        path.write_bytes(data)
    else:
        manager.storage.save(manager._scoped_key(f"checkpoints/{path.name}"), data)


def test_overwrite_preserves_old_reader_and_publishes_complete_pair(manager, monkeypatch):
    old = _save(manager)
    original = CheckpointManager.save

    def publish(self, step, payload):
        # New weights are already durable, but JSON still references the old pair.
        assert self.load_step(step) == old
        assert self.load_weights_bytes(step) == b"old"
        assert self.load_referenced_weights(step, payload["torch_weights_ref"]) == b"new"
        return original(self, step, payload)

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointManager, "save", publish)
        new = _save(manager, b"new")
    assert manager.load_weights_bytes(4) == b"new"
    assert manager.load_referenced_weights(4, old["torch_weights_ref"]) == b"old"
    assert old["torch_weights_ref"] != new["torch_weights_ref"]
    assert manager.list_steps() == [4]


@pytest.mark.parametrize("acknowledged_late", [False, True])
def test_failed_metadata_publication_never_deletes_referenced_weights(manager, monkeypatch, acknowledged_late):
    old = _save(manager)
    original = CheckpointManager.save

    def fail(self, step, payload):
        if acknowledged_late:
            original(self, step, payload)
        raise OSError("metadata acknowledgement lost")

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointManager, "save", fail)
        with pytest.raises(OSError, match="acknowledgement lost"):
            _save(manager, b"new")
    assert manager.load_weights_bytes(4) == (b"new" if acknowledged_late else b"old")
    assert manager.load_referenced_weights(4, old["torch_weights_ref"]) == b"old"


@pytest.mark.parametrize("corrupt", [b"bad", b"truncated-data"])
def test_corruption_is_rejected_without_fallback_to_legacy(manager, corrupt):
    payload = _save(manager)
    manager.save_weights_bytes(4, b"legacy")
    _replace_weights(manager, payload, corrupt)
    with pytest.raises(ValueError, match="integrity check failed"):
        manager.load_weights_bytes(4)


@pytest.mark.parametrize("field,value", [
    ("schema_version", 2), ("schema_version", True), ("step", 5),
    ("generation", "../outside"), ("generation", "/absolute"),
    ("size_bytes", -1), ("size_bytes", True), ("sha256", "invalid"),
])
def test_invalid_references_are_rejected_before_storage_access(tmp_path, field, value):
    manager = CheckpointManager(tmp_path)
    payload = _save(manager)
    reference = {**payload["torch_weights_ref"], field: value}
    with pytest.raises(ValueError, match="Invalid checkpoint weights reference"):
        manager.load_referenced_weights(4, reference)


def test_prune_removes_all_generations_but_keeps_other_steps(manager):
    first = _save(manager)
    second = _save(manager, b"new")
    manager.save_weights_bytes(4, b"legacy")
    _save(manager, b"latest", step=5)
    assert manager.prune_keep_last(1) == [4]
    assert manager.list_steps() == [5]
    assert manager.load_weights_bytes(5) == b"latest"
    assert manager.load_legacy_weights_bytes(4) is None
    for payload in (first, second):
        with pytest.raises(ValueError, match="weights sidecar missing"):
            manager.load_referenced_weights(4, payload["torch_weights_ref"])


def test_prune_is_idempotent_when_another_resumer_deletes_checkpoint(manager, monkeypatch):
    manager.save(1, {"step": 1})
    manager.save(2, {"step": 2})
    delete_step = CheckpointManager.delete_step

    def another_rank_deleted(self, step):
        if step == 1:
            assert delete_step(self, step)
            return False
        return delete_step(self, step)

    monkeypatch.setattr(CheckpointManager, "delete_step", another_rank_deleted)

    assert manager.prune_keep_last(1) == [1]
    assert manager.list_steps() == [2]


def test_orphan_generation_is_not_a_checkpoint_and_can_be_cleaned(manager, monkeypatch):
    def fail(*args):
        raise OSError("unpublished")

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointManager, "save", fail)
        with pytest.raises(OSError, match="unpublished"):
            _save(manager)
    assert manager.list_steps() == []
    assert manager.load_latest() is None
    assert manager.delete_weights(4)
    assert not manager.delete_weights(4)


def test_failed_metadata_delete_keeps_weights_and_namespace_isolation(tmp_path):
    class Storage(InMemoryStorageBackend):
        def delete(self, key):
            if key == "run/checkpoints/step-00004":
                return False
            return super().delete(key)

    storage = Storage()
    manager = CheckpointManager(tmp_path, storage, "run")
    other = CheckpointManager(tmp_path, storage, "run/other")
    _save(manager)
    _save(other, b"other")
    assert manager.delete_step(4) is False
    with pytest.raises(OSError, match="weights retained"):
        manager.prune_keep_last(0)
    assert manager.load_weights_bytes(4) == b"old"
    manager.delete_weights(4)
    assert other.load_weights_bytes(4) == b"other"


def test_invalid_metadata_and_empty_weights_create_no_artifacts(manager):
    with pytest.raises(TypeError):
        manager.save_with_weights(4, {"invalid": object()}, b"weights")
    with pytest.raises(ValueError, match="non-empty"):
        manager.save_with_weights(4, {}, b"")
    with pytest.raises(ValueError, match="does not match"):
        manager.save_with_weights(4, {"state": {"step": 5}}, b"weights")
    assert manager.list_steps() == []
    assert not manager.delete_weights(4)


class _Backend:
    weights = b"old"
    loaded = None

    def save_weights_bytes(self):
        return self.weights

    def load_weights_bytes(self, data):
        self.loaded = data


def _runtime(manager):
    runtime = Runtime(lambda _: {}, Graph(), Goal(), checkpoint_manager=manager, backend=_Backend())
    runtime.state.step = 4
    return runtime


def test_runtime_restores_captured_generation_after_same_step_overwrite(manager):
    runtime = _runtime(manager)
    runtime.save_checkpoint()
    old = manager.load_step(4)
    runtime.backend.weights = b"new"
    runtime.save_checkpoint()
    runtime.restore_from_payload(old)
    assert runtime.backend.loaded == b"old"
    runtime.restore_latest_checkpoint()
    assert runtime.backend.loaded == b"new"


def test_runtime_validates_integrity_before_changing_control_or_backend(manager):
    payload = _save(manager)
    _replace_weights(manager, payload, b"bad")
    runtime = _runtime(manager)
    runtime.state.step = 1
    before = deepcopy(runtime.snapshot())
    with pytest.raises(ValueError, match="integrity check failed"):
        runtime.restore_from_payload(payload)
    assert runtime.backend.loaded is None
    assert runtime.snapshot() == before


def test_legacy_payload_remains_readable_after_upgrade(manager):
    manager.save_weights_bytes(4, b"legacy")
    old = {"state": {"step": 4}, "torch_weights": "sidecar"}
    manager.save(4, old)
    _save(manager, b"new")
    runtime = _runtime(manager)
    runtime.restore_from_payload(old)
    assert runtime.backend.loaded == b"legacy"
    assert manager.load_weights_bytes(4) == b"new"


def test_weight_write_failure_preserves_published_pair(manager, monkeypatch):
    old = _save(manager)

    def fail(*args):
        raise OSError("weight write failed")

    with monkeypatch.context() as patch:
        if manager.storage is None:
            patch.setattr(_atomic_io.os, "replace", fail)
        else:
            patch.setattr(manager.storage, "save", fail)
        with pytest.raises(OSError, match="weight write failed"):
            _save(manager, b"new")
    assert manager.load_step(4) == old
    assert manager.load_weights_bytes(4) == b"old"


def test_empty_export_on_writer_is_not_published(manager):
    runtime = _runtime(manager)
    runtime.save_checkpoint()
    runtime.backend.weights = b""
    with pytest.raises(ValueError, match="non-empty"):
        runtime.save_checkpoint()
    assert manager.load_weights_bytes(4) == b"old"


def test_versioned_restore_supports_local_path_only_loader(tmp_path):
    class Backend:
        loaded = None

        def load_weights(self, path):
            self.loaded = path.read_bytes()

    manager = CheckpointManager(tmp_path)
    payload = _save(manager)
    runtime = _runtime(manager)
    runtime.backend = Backend()
    runtime.restore_from_payload(payload)
    assert runtime.backend.loaded == b"old"
