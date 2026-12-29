"""CLI artifact storage-scan helper tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from wetrain.cli import main
from wetrain.cli.helpers import build_artifact_registry
from wetrain.memory.storage import LocalStorageBackend


def test_build_artifact_registry_storage_only(tmp_path: Path) -> None:
    storage_root = tmp_path / "store"
    backend = LocalStorageBackend(storage_root)
    backend.save_json(
        "exp-a/manifest",
        {"experiment": "exp-a", "status": "done", "best_metric": 0.3, "primary_metric": "loss"},
    )
    args = argparse.Namespace(
        root=str(tmp_path / "empty-artifacts"),
        storage_root=str(storage_root),
        storage_backend=None,
        storage_prefix="",
        storage_only=True,
        storage_bucket=None,
        storage_endpoint=None,
        storage_region=None,
        storage_profile=None,
        storage_project=None,
        storage_local_root=".wetrain",
    )
    registry = build_artifact_registry(args)
    runs = registry.runs()
    assert len(runs) == 1
    assert runs[0].experiment == "exp-a"
    assert runs[0].storage_key == "exp-a/manifest"


def test_cli_artifacts_list_with_storage_root(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "artifacts"
    storage_root = tmp_path / "store"
    storage_root.mkdir()
    LocalStorageBackend(storage_root).save_json(
        "cli-run/manifest",
        {"experiment": "cli-run", "status": "done", "step": 3, "best_metric": 0.1, "primary_metric": "loss"},
    )
    code = main(
        [
            "artifacts",
            "list",
            "--root",
            str(root),
            "--storage-root",
            str(storage_root),
            "--storage-only",
            "--json",
        ]
    )
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["experiment"] == "cli-run"
    assert payload[0]["storage_key"] == "cli-run/manifest"


def test_build_artifact_registry_storage_only_requires_backend() -> None:
    args = argparse.Namespace(
        root="artifacts",
        storage_root=None,
        storage_backend=None,
        storage_prefix="",
        storage_only=True,
        storage_bucket=None,
        storage_endpoint=None,
        storage_region=None,
        storage_profile=None,
        storage_project=None,
        storage_local_root=".wetrain",
    )
    with pytest.raises(SystemExit, match="storage-only"):
        build_artifact_registry(args)
