"""Stability test helper utilities."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast


def normalize_workload_output(output: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(output, Mapping):
        raise TypeError("Workload step function must return a mapping.")
    layered_keys = {"metrics", "optimization", "representation", "runtime", "data", "diagnostics"}
    if any(key in output for key in layered_keys):
        normalized: dict[str, Any] = {}
        for key in layered_keys:
            if key not in output:
                continue
            value = output[key]
            if not isinstance(value, Mapping):
                raise TypeError(f"Workload output['{key}'] must be a mapping.")
            normalized[key] = dict(value)
        return normalized
    return {"metrics": dict(output)}


def manifest_path(graph_snapshot: dict[str, dict[str, Any]]) -> Path | None:
    artifact = graph_snapshot.get("artifact_manifest", {})
    config = artifact.get("config", {}) if isinstance(artifact, dict) else {}
    value = config.get("path")
    if not isinstance(value, str) or not value:
        return None
    return Path(value)


def load_manifest(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.exists():
        return None
    return cast(dict[str, Any] | None, json.loads(path.read_text(encoding="utf-8")))


def memory_records(manifest: dict[str, Any] | None, bridge: Any) -> int:
    if manifest is not None:
        artifacts = manifest.get("artifacts", {})
        if isinstance(artifacts, dict) and isinstance(artifacts.get("memory_records"), int):
            return int(artifacts["memory_records"])
    if bridge.memory is None:
        return 0
    return len(bridge.memory.records())


def metric_values(manifest: dict[str, Any] | None, bridge: Any, metric: str) -> list[float]:
    records: list[dict[str, Any]] = []
    if bridge.memory is not None:
        records = bridge.memory.records()
    elif manifest is not None:
        artifacts = manifest.get("artifacts", {})
        memory_path = artifacts.get("memory_path") if isinstance(artifacts, dict) else None
        if isinstance(memory_path, str) and memory_path and Path(memory_path).exists():
            records = [
                json.loads(line)
                for line in Path(memory_path).read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
    values: list[float] = []
    for record in records:
        metrics = record.get("metrics", {})
        value = metrics.get(metric) if isinstance(metrics, dict) else None
        number = safe_float(value)
        if number is not None:
            values.append(number)
    return values


def checkpoint_count(manifest: dict[str, Any] | None) -> int:
    if manifest is None:
        return 0
    artifacts = manifest.get("artifacts", {})
    checkpoint_dir = artifacts.get("checkpoint_dir") if isinstance(artifacts, dict) else None
    if not isinstance(checkpoint_dir, str):
        return 0
    path = Path(checkpoint_dir)
    if not path.exists():
        return 0
    return len(list(path.glob("step-*.json")))


def latest_checkpoint_exists(manifest: dict[str, Any] | None) -> bool:
    if manifest is None:
        return False
    artifacts = manifest.get("artifacts", {})
    latest = artifacts.get("latest_checkpoint") if isinstance(artifacts, dict) else None
    return isinstance(latest, str) and bool(latest) and Path(latest).exists()


def safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def metric_improvement(first: float | None, final: float | None, direction: str) -> float | None:
    if first is None or final is None:
        return None
    if direction == "max":
        return safe_float(final - first)
    return safe_float(first - final)


def metric_is_improved(first: float | None, final: float | None, direction: str) -> bool:
    improvement = metric_improvement(first, final, direction)
    return improvement is not None and improvement > 0.0
