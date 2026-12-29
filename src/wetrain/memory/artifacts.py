from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .storage import StorageBackend

ARTIFACT_PATTERNS: dict[str, tuple[str, ...]] = {
    "execution_spec": ("execution_spec.json", "*-execution-spec.json"),
    "dashboard_json": ("dashboard/dashboard.json",),
    "dashboard_html": ("dashboard/dashboard.html",),
    "multi_run_dashboard_json": ("dashboard/runs-dashboard.json",),
    "multi_run_dashboard_html": ("dashboard/runs-dashboard.html",),
    "memory_graph": ("memory/graph.json",),
    "memory_graph_dashboard_json": ("memory-dashboard/memory-graph-dashboard.json",),
    "memory_graph_dashboard_html": ("memory-dashboard/memory-graph-dashboard.html",),
    "memory_graph_cypher": ("external/graph.cypher",),
    "memory_vector_documents": ("external/vector-documents.jsonl",),
    "sqlite_memory_store": ("memory-store.sqlite",),
    "deepspeed_config": ("deepspeed_config.json",),
}

MANIFEST_KEY_NAMES = frozenset({"manifest", "manifest.json"})


def manifest_storage_key(experiment: str, *, prefix: str = "") -> str:
    """Canonical storage key for a run manifest.

    Layout: ``{prefix?}{experiment}/manifest`` (JSON extension is backend-specific).
    """
    name = experiment.strip().strip("/") or "run"
    base = f"{name}/manifest"
    prefix = prefix.strip().strip("/")
    return f"{prefix}/{base}" if prefix else base


def is_manifest_storage_key(key: str) -> bool:
    """Return True when a storage key looks like a WeTrain run manifest."""
    normalized = key.replace("\\", "/").rstrip("/")
    leaf = normalized.rsplit("/", 1)[-1]
    if leaf in MANIFEST_KEY_NAMES:
        return True
    # Legacy single-slot key from early storage mirroring.
    return normalized in {"artifacts/manifest", "artifacts/manifest.json"}


@dataclass(slots=True)
class ArtifactRun:
    """A discovered WeTrain run manifest (local path and/or storage key)."""

    path: Path
    manifest: dict[str, Any]
    storage_key: str | None = None
    storage: StorageBackend | None = None

    @property
    def experiment(self) -> str:
        return str(self.manifest.get("experiment", self.path.parent.name))

    @property
    def status(self) -> str:
        return str(self.manifest.get("status", "unknown"))

    @property
    def is_remote(self) -> bool:
        return self.storage is not None and self.storage_key is not None

    @property
    def location(self) -> str:
        if self.storage_key:
            return f"storage://{self.storage_key}"
        return str(self.path)

    @property
    def storage_root_key(self) -> str | None:
        """Prefix under which sidecar artifact keys for this run are stored."""
        if not self.storage_key:
            return None
        key = self.storage_key.replace("\\", "/")
        if "/" not in key:
            return ""
        parent = key.rsplit("/", 1)[0]
        # Legacy flat key has no experiment prefix for sidecars.
        if parent in {"artifacts", ""}:
            return None
        return parent

    @property
    def root(self) -> Path:
        root = self.manifest.get("artifacts", {}).get("root")
        if root is not None:
            return Path(root)
        if self.storage_key and self.path.as_posix().startswith("storage:"):
            prefix = self.storage_root_key or self.experiment
            return Path(prefix)
        return self.path.parent

    def metric(self, name: str) -> float | None:
        metrics = self.manifest.get("metrics", {})
        if isinstance(metrics, dict) and isinstance(metrics.get(name), (int, float)):
            return float(metrics[name])
        if self.manifest.get("primary_metric") == name:
            best_metric = self.manifest.get("best_metric")
            if isinstance(best_metric, (int, float)):
                return float(best_metric)
            final_metric = self.manifest.get("final_metric")
            if isinstance(final_metric, (int, float)):
                return float(final_metric)
        return None

    def artifact_path(self, name: str) -> Path | None:
        value = self.manifest.get("artifacts", {}).get(name)
        if value:
            return Path(value)
        return self.discover_artifact(name)

    def discover_artifact(self, name: str) -> Path | None:
        patterns = ARTIFACT_PATTERNS.get(name, (name,))
        for pattern in patterns:
            direct = self.root / pattern
            if direct.exists():
                return direct
            matches = sorted(self.root.glob(pattern))
            if matches:
                return matches[0]
        return None

    def artifact_ref(self, name: str) -> str | None:
        """Local path string or ``storage://`` URI for a named artifact."""
        value = self.manifest.get("artifacts", {}).get(name)
        if isinstance(value, str) and value:
            local = Path(value)
            if local.exists() or not self.is_remote:
                return value
        path = self.discover_artifact(name)
        if path is not None:
            return str(path)
        return self._discover_storage_ref(name)

    def _discover_storage_ref(self, name: str) -> str | None:
        if self.storage is None:
            return None
        root_key = self.storage_root_key
        if root_key is None:
            return None
        patterns = ARTIFACT_PATTERNS.get(name, (name,))
        # Prefer an exact key probe before listing (cheaper on cloud backends).
        for pattern in patterns:
            if any(ch in pattern for ch in "*?[]"):
                continue
            key = f"{root_key}/{pattern}" if root_key else pattern
            # Strip trailing .json because LocalStorageBackend appends extension.
            probe = key[:-5] if key.endswith(".json") else key
            for candidate in (probe, key):
                if self.storage.exists(candidate):
                    return f"storage://{candidate}"
        prefix = f"{root_key}/" if root_key else ""
        try:
            keys = self.storage.list_keys(prefix)
        except Exception:  # noqa: BLE001
            return None
        relative_keys = []
        for key in keys:
            if prefix and key.startswith(prefix):
                relative_keys.append(key[len(prefix) :])
            elif not prefix:
                relative_keys.append(key)
        for pattern in patterns:
            pattern_no_ext = pattern[:-5] if pattern.endswith(".json") else pattern
            for key, rel in zip(keys, relative_keys, strict=True):
                if fnmatch.fnmatch(rel, pattern) or fnmatch.fnmatch(rel, pattern_no_ext):
                    return f"storage://{key}"
        return None

    def discovered_artifacts(self) -> dict[str, str]:
        discovered: dict[str, str] = {}
        for name in sorted(ARTIFACT_PATTERNS):
            ref = self.artifact_ref(name)
            if ref is not None:
                discovered[name] = ref
        for name, value in self.manifest.get("artifacts", {}).items():
            if isinstance(value, str) and value:
                discovered.setdefault(name, value)
        if self.storage_key:
            discovered.setdefault("storage_manifest", f"storage://{self.storage_key}")
        return discovered

    def summary(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "status": self.status,
            "step": self.manifest.get("step"),
            "primary_metric": self.manifest.get("primary_metric"),
            "best_metric": self.manifest.get("best_metric"),
            "final_metric": self.manifest.get("final_metric"),
            "manifest_path": self.location,
            "artifact_root": str(self.root),
            "storage_key": self.storage_key,
            "remote": self.is_remote,
            "discovered_artifacts": self.discovered_artifacts(),
        }


class ArtifactRegistry:
    """Discover run manifests under a local artifact root and/or a StorageBackend."""

    def __init__(
        self,
        root: str | Path = "artifacts",
        *,
        storage: StorageBackend | None = None,
        storage_prefix: str = "",
        include_local: bool = True,
    ) -> None:
        self.root = Path(root)
        self.storage = storage
        self.storage_prefix = storage_prefix.strip().strip("/")
        self.include_local = include_local

    @classmethod
    def from_storage(
        cls,
        storage: StorageBackend,
        *,
        prefix: str = "",
        root: str | Path = "artifacts",
    ) -> ArtifactRegistry:
        """Build a registry that only scans the given storage backend."""
        return cls(root, storage=storage, storage_prefix=prefix, include_local=False)

    def runs(self) -> list[ArtifactRun]:
        by_experiment: dict[str, ArtifactRun] = {}
        if self.include_local:
            for run in self._scan_local():
                by_experiment[run.experiment] = run
        if self.storage is not None:
            for run in self._scan_storage():
                existing = by_experiment.get(run.experiment)
                if existing is None:
                    by_experiment[run.experiment] = run
                    continue
                # Prefer local path for filesystem ops; attach storage metadata.
                existing.storage_key = existing.storage_key or run.storage_key
                existing.storage = existing.storage or run.storage
        return sorted(by_experiment.values(), key=lambda item: item.experiment)

    def _scan_local(self) -> list[ArtifactRun]:
        if not self.root.exists():
            return []
        runs: list[ArtifactRun] = []
        for path in sorted(self.root.glob("**/manifest.json")):
            try:
                manifest = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(manifest, dict):
                continue
            runs.append(ArtifactRun(path=path, manifest=manifest))
        return runs

    def _scan_storage(self) -> list[ArtifactRun]:
        assert self.storage is not None
        list_prefix = f"{self.storage_prefix}/" if self.storage_prefix else ""
        try:
            keys = self.storage.list_keys(list_prefix)
        except Exception:  # noqa: BLE001
            return []
        runs: list[ArtifactRun] = []
        for key in keys:
            if self.storage_prefix:
                rel = key[len(list_prefix) :] if key.startswith(list_prefix) else key
                if not is_manifest_storage_key(rel) and not is_manifest_storage_key(key):
                    continue
            elif not is_manifest_storage_key(key):
                continue
            payload = self.storage.load_json(key)
            if not isinstance(payload, dict):
                continue
            experiment = str(payload.get("experiment") or _experiment_from_manifest_key(key))
            # Synthetic path: avoid ``storage://`` because Path collapses ``://``.
            path = Path(f"storage:{key}")
            runs.append(
                ArtifactRun(
                    path=path,
                    manifest=payload,
                    storage_key=key,
                    storage=self.storage,
                )
            )
            # Ensure experiment property is stable even if payload omits it.
            if "experiment" not in payload:
                payload["experiment"] = experiment
        return runs

    def get(self, experiment: str) -> ArtifactRun | None:
        for run in self.runs():
            if run.experiment == experiment:
                return run
        return None

    def best(self, metric: str = "loss", direction: str = "min") -> ArtifactRun | None:
        scored = [(run, run.metric(metric)) for run in self.runs()]
        candidates = [(run, score) for run, score in scored if score is not None]
        if not candidates:
            return None
        reverse = direction == "max"
        return sorted(candidates, key=lambda item: float(item[1]), reverse=reverse)[0][0]

    def summaries(self) -> list[dict[str, Any]]:
        return [run.summary() for run in self.runs()]

    def index(self, *, metric: str = "loss", direction: str = "min") -> dict[str, Any]:
        best = self.best(metric=metric, direction=direction)
        payload: dict[str, Any] = {
            "root": str(self.root),
            "metric": metric,
            "direction": direction,
            "run_count": len(self.runs()),
            "best_run": best.summary() if best is not None else None,
            "runs": self.summaries(),
        }
        if self.storage is not None:
            payload["storage"] = type(self.storage).__name__
            payload["storage_prefix"] = self.storage_prefix or None
            payload["include_local"] = self.include_local
        return payload

    def export_index(
        self,
        path: str | Path | None = None,
        *,
        metric: str = "loss",
        direction: str = "min",
        mirror_storage: bool = False,
    ) -> Path | str:
        index = self.index(metric=metric, direction=direction)
        output_path = Path(path) if path is not None else self.root / "artifact-index.json"
        if self.include_local or path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(index, indent=2, sort_keys=True),
                encoding="utf-8",
            )
        storage_uri: str | None = None
        if mirror_storage and self.storage is not None:
            key = f"{self.storage_prefix}/artifact-index" if self.storage_prefix else "artifact-index"
            storage_uri = self.storage.save_json(key, index)
        if not self.include_local and path is None and storage_uri is not None:
            return storage_uri
        return output_path


def _experiment_from_manifest_key(key: str) -> str:
    normalized = key.replace("\\", "/").rstrip("/")
    leaf = normalized.rsplit("/", 1)[-1]
    parent = normalized.rsplit("/", 1)[0] if "/" in normalized else ""
    if leaf in MANIFEST_KEY_NAMES and parent and parent != "artifacts":
        return parent.rsplit("/", 1)[-1]
    return parent or "run"
