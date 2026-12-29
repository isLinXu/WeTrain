"""ArtifactRegistry remote (storage-backed) scan tests."""

from __future__ import annotations

import json
from pathlib import Path

from wetrain import ArtifactRegistry, InMemoryStorageBackend, manifest_storage_key


def test_manifest_storage_key_layout() -> None:
    assert manifest_storage_key("exp-a") == "exp-a/manifest"
    assert manifest_storage_key("exp-a", prefix="team") == "team/exp-a/manifest"


def test_registry_scans_storage_manifests() -> None:
    storage = InMemoryStorageBackend()
    storage.save_json(
        "run-a/manifest",
        {"experiment": "run-a", "status": "done", "metrics": {"loss": 1.2}, "primary_metric": "loss", "best_metric": 1.2},
    )
    storage.save_json(
        "run-b/manifest",
        {"experiment": "run-b", "status": "done", "metrics": {"loss": 0.4}, "primary_metric": "loss", "best_metric": 0.4},
    )
    storage.save_json("run-b/dashboard/dashboard", {"ok": True})  # LocalStorage-style key without .json
    storage.save("run-b/memory/graph.json", b"{}")

    registry = ArtifactRegistry.from_storage(storage)
    assert [run.experiment for run in registry.runs()] == ["run-a", "run-b"]
    best = registry.best("loss", direction="min")
    assert best is not None and best.experiment == "run-b"
    assert best.is_remote is True
    assert best.location == "storage://run-b/manifest"
    assert best.artifact_ref("dashboard_json") == "storage://run-b/dashboard/dashboard"
    assert best.artifact_ref("memory_graph") == "storage://run-b/memory/graph.json"

    index = registry.index()
    assert index["run_count"] == 2
    assert index["storage"] == "InMemoryStorageBackend"
    uri = registry.export_index(mirror_storage=True)
    assert isinstance(uri, str) and uri.startswith("memory://")
    assert storage.exists("artifact-index")


def test_registry_scans_legacy_flat_manifest_key() -> None:
    storage = InMemoryStorageBackend()
    storage.save_json(
        "artifacts/manifest",
        {"experiment": "legacy", "status": "done", "best_metric": 0.1, "primary_metric": "loss"},
    )
    run = ArtifactRegistry.from_storage(storage).get("legacy")
    assert run is not None
    assert run.storage_key == "artifacts/manifest"


def test_registry_merges_local_and_storage(tmp_path: Path) -> None:
    local_root = tmp_path / "artifacts"
    run_dir = local_root / "local-only"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        '{"experiment": "local-only", "status": "done", "best_metric": 0.9, "primary_metric": "loss"}',
        encoding="utf-8",
    )
    hybrid = local_root / "hybrid"
    hybrid.mkdir(parents=True)
    (hybrid / "manifest.json").write_text(
        json.dumps(
            {
                "experiment": "hybrid",
                "status": "local",
                "best_metric": 0.5,
                "primary_metric": "loss",
                "artifacts": {"root": hybrid.as_posix()},
            }
        ),
        encoding="utf-8",
    )

    storage = InMemoryStorageBackend()
    storage.save_json(
        "hybrid/manifest",
        {"experiment": "hybrid", "status": "remote", "best_metric": 0.5, "primary_metric": "loss"},
    )
    storage.save_json(
        "remote-only/manifest",
        {"experiment": "remote-only", "status": "done", "best_metric": 0.2, "primary_metric": "loss"},
    )

    registry = ArtifactRegistry(local_root, storage=storage)
    names = [run.experiment for run in registry.runs()]
    assert names == ["hybrid", "local-only", "remote-only"]
    hybrid_run = registry.get("hybrid")
    assert hybrid_run is not None
    assert hybrid_run.path == hybrid / "manifest.json"
    assert hybrid_run.storage_key == "hybrid/manifest"
    assert hybrid_run.status == "local"  # local manifest wins
    assert registry.get("remote-only") is not None and registry.get("remote-only").is_remote


def test_registry_respects_storage_prefix() -> None:
    storage = InMemoryStorageBackend()
    storage.save_json("team/alpha/manifest", {"experiment": "alpha", "status": "done", "best_metric": 1.0})
    storage.save_json("other/beta/manifest", {"experiment": "beta", "status": "done", "best_metric": 2.0})
    registry = ArtifactRegistry.from_storage(storage, prefix="team")
    assert [run.experiment for run in registry.runs()] == ["alpha"]
    assert registry.runs()[0].storage_key == "team/alpha/manifest"
