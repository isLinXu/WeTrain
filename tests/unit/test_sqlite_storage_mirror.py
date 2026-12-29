"""SQLite memory-store storage mirror + namespaced checkpoint/memory keys."""

from __future__ import annotations

from pathlib import Path

from wetrain import InMemoryStorageBackend, SQLiteMemoryStore, memory_store_storage_key
from wetrain.memory import MemoryGraph, MemoryGraphEdge, MemoryGraphNode
from wetrain.memory.checkpoint import (
    CheckpointManager,
    build_checkpoint_manager,
    build_memory_storage,
    default_memory_storage_prefix,
)


def test_default_memory_storage_prefix() -> None:
    assert default_memory_storage_prefix("artifacts/exp/memory/records.jsonl") == "exp/memory"
    assert default_memory_storage_prefix(Path("/tmp/foo/bar/memory/records.jsonl")) == "bar/memory"


def test_checkpoint_manager_namespaces_storage_keys() -> None:
    storage = InMemoryStorageBackend()
    mgr = CheckpointManager(directory=Path("/tmp/unused"), storage=storage, storage_namespace="exp-a")
    mgr.save(3, {"step": 3})
    assert storage.exists("exp-a/checkpoints/step-00003")
    assert mgr.list_steps() == [3]
    assert mgr.load_step(3)["step"] == 3
    assert mgr.load_latest()["step"] == 3


def test_build_memory_storage_uses_clean_prefix() -> None:
    storage = InMemoryStorageBackend()
    mem = build_memory_storage(
        "artifacts/demo/memory/records.jsonl",
        storage=storage,
    )
    mem.append({"experiment": "demo", "metrics": {"loss": 1.0}, "tags": {}})
    assert storage.exists("demo/memory/records/00000000")


def test_sqlite_push_pull_roundtrip(tmp_path: Path) -> None:
    graph = MemoryGraph(
        nodes=[MemoryGraphNode(id="n1", kind="metric", attributes={"name": "loss"})],
        edges=[MemoryGraphEdge(source="n1", target="n1", relation="self", attributes={})],
    )
    local = tmp_path / "memory-store.sqlite"
    store = SQLiteMemoryStore(local)
    stats = store.upsert_graph(graph)
    assert stats.node_count == 1

    storage = InMemoryStorageBackend()
    key = memory_store_storage_key("demo")
    uri = store.push_to_storage(storage, key)
    assert uri.startswith("memory://")
    assert storage.exists(key)

    pulled_path = tmp_path / "pulled.sqlite"
    pulled = SQLiteMemoryStore.pull_from_storage(storage, key, pulled_path)
    assert pulled.stats().node_count == 1
    docs = pulled.search_documents("loss")
    assert docs
    assert any("loss" in doc.text.lower() or "loss" in str(doc.metadata).lower() for doc in docs)


def test_build_checkpoint_manager_namespace() -> None:
    storage = InMemoryStorageBackend()
    mgr = build_checkpoint_manager("/tmp/ck", storage=storage, storage_namespace="ns")
    mgr.save(1, {"step": 1})
    assert storage.exists("ns/checkpoints/step-00001")
