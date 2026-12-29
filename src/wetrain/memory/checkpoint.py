from __future__ import annotations

import json
import re
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

from ..governance.step_validation import validate_step_index
from ._atomic_io import atomic_write_bytes
from .storage import StorageBackend

if TYPE_CHECKING:
    from .core import MemoryGraph


@dataclass(slots=True)
class CheckpointManager:
    """Persist and restore runtime snapshots for recovery and replay.

    When a ``StorageBackend`` is provided, all persistence goes through it
    (enabling S3, GCS, or any custom backend). Without one, the manager
    falls back to direct local filesystem I/O for backward compatibility.

    ``storage_namespace`` scopes cloud/local-backend keys under
    ``{namespace}/checkpoints/...`` so multiple experiments can share one backend.
    """

    directory: Path
    storage: StorageBackend | None = None
    storage_namespace: str = ""

    def __post_init__(self) -> None:
        if self.storage is None:
            self.directory.mkdir(parents=True, exist_ok=True)
        self.storage_namespace = self.storage_namespace.strip().strip("/")

    # ── Save ──────────────────────────────────────────────────────────

    @staticmethod
    def _validate_payload_step(step: int, payload: dict[str, Any]) -> None:
        payload_step = step
        if "step" in payload:
            payload_step = validate_step_index(payload["step"], name="checkpoint payload step")
        state = payload.get("state")
        state_step = (
            validate_step_index(state["step"], name="checkpoint state step")
            if isinstance(state, dict) and "step" in state
            else step
        )
        if payload_step != step or state_step != step:
            raise ValueError("Checkpoint payload step does not match publication step")

    def path_for_step(self, step: int) -> Path:
        step = validate_step_index(step, name="checkpoint step")
        return self.directory / f"step-{step:05d}.json"

    def weights_path_for_step(self, step: int) -> Path:
        step = validate_step_index(step, name="checkpoint step")
        return self.directory / f"step-{step:05d}.weights.pt"

    def _scoped_key(self, relative: str) -> str:
        if self.storage_namespace:
            return f"{self.storage_namespace}/{relative}"
        return relative

    def _key_for_step(self, step: int) -> str:
        step = validate_step_index(step, name="checkpoint step")
        return self._scoped_key(f"checkpoints/step-{step:05d}")

    def _weights_key_for_step(self, step: int) -> str:
        # Include the full suffix so LocalStorageBackend does not append ".json".
        step = validate_step_index(step, name="checkpoint step")
        return self._scoped_key(f"checkpoints/step-{step:05d}.weights.pt")

    def _checkpoint_list_prefix(self) -> str:
        return self._scoped_key("checkpoints/step-")

    @staticmethod
    def _parse_checkpoint_step(key: str) -> int | None:
        """Parse a JSON checkpoint step from a storage key; ignore weight sidecars."""
        try:
            tail = key.rsplit("step-", 1)[-1]
        except IndexError:
            return None
        if tail.endswith(".weights.pt"):
            return None
        if tail.endswith(".json"):
            tail = tail[: -len(".json")]
        if not tail.isdigit():
            return None
        return int(tail)

    def save(self, step: int, payload: dict[str, Any]) -> Path | str:
        """Save a checkpoint. Returns the path (local) or URI (storage backend)."""
        step = validate_step_index(step, name="checkpoint step")
        self._validate_payload_step(step, payload)
        data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        if self.storage is not None:
            uri = self.storage.save(self._key_for_step(step), data)
            return uri
        path = self.path_for_step(step)
        atomic_write_bytes(path, data)
        return path

    def save_with_weights(self, step: int, payload: dict[str, Any], data: bytes) -> Path | str:
        """Publish versioned weights first, then the JSON that references them.

        Previous generations remain readable until delete_step/prune. Failed or
        uncertain publication may leave an orphan, which is safer than deleting
        weights that an acknowledged-late JSON write might already reference.
        Remote backends must provide atomic replacement of individual objects.
        """
        step = validate_step_index(step, name="checkpoint step")
        if not isinstance(data, bytes) or not data:
            raise ValueError("Checkpoint weights must be non-empty bytes")
        state = payload.get("state", {})
        if not isinstance(state, dict):
            raise ValueError("Checkpoint payload step does not match publication step")
        self._validate_payload_step(step, payload)
        reference = {
            "schema_version": 1,
            "step": step,
            "generation": uuid4().hex,
            "size_bytes": len(data),
            "sha256": sha256(data).hexdigest(),
        }
        manifest = {**payload, "torch_weights": "sidecar", "torch_weights_ref": reference}
        # Reject unserializable metadata before creating any files.
        json.dumps(manifest, indent=2, sort_keys=True)
        name = self.weights_path_for_reference(step, reference).name
        if self.storage is not None:
            self.storage.save(self._scoped_key(f"checkpoints/{name}"), data)
        else:
            atomic_write_bytes(self.directory / name, data)
        return self.save(step, manifest)

    def weights_path_for_reference(self, step: int, reference: dict[str, Any]) -> Path:
        """Validate a versioned reference and resolve its local sidecar path.

        Only a generated basename is accepted; checkpoint data cannot select an
        arbitrary local path or storage key. With storage, this path is logical.
        """
        step = validate_step_index(step, name="checkpoint step")
        if not isinstance(reference, dict):
            raise ValueError("Invalid checkpoint weights reference")
        version = reference.get("schema_version")
        stored_step = reference.get("step")
        generation = reference.get("generation")
        size = reference.get("size_bytes")
        digest = reference.get("sha256")
        if (
            type(version) is not int or version != 1
            or type(stored_step) is not int or stored_step != step or stored_step < 0
            or not isinstance(generation, str) or re.fullmatch(r"[0-9a-f]{32}", generation) is None
            or type(size) is not int or size <= 0
            or not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
        ):
            raise ValueError("Invalid checkpoint weights reference schema, step, generation, size, or digest")
        return self.directory / f"step-{step:05d}.weights-{generation}.pt"

    def load_referenced_weights(self, step: int, reference: dict[str, Any]) -> bytes:
        """Load the exact generation and verify size/hash before native loading."""
        path = self.weights_path_for_reference(step, reference)
        if self.storage is not None:
            data = self.storage.load(self._scoped_key(f"checkpoints/{path.name}"))
        else:
            data = path.read_bytes() if path.exists() else None
        if data is None:
            raise ValueError(f"Resume failed: torch weights sidecar missing for step {step}, generation {reference['generation']}")
        if len(data) != reference["size_bytes"] or sha256(data).hexdigest() != reference["sha256"]:
            raise ValueError(f"Resume failed: checkpoint weights integrity check failed for step {step}")
        return data

    def save_weights_bytes(self, step: int, data: bytes) -> Path | str:
        """Persist torch weight sidecar bytes for *step*."""
        step = validate_step_index(step, name="checkpoint step")
        if self.storage is not None:
            return self.storage.save(self._weights_key_for_step(step), data)
        path = self.weights_path_for_step(step)
        atomic_write_bytes(path, data)
        return path

    def load_weights_bytes(self, step: int) -> bytes | None:
        """Load the published generation, or legacy sidecar bytes if unversioned.

        Missing legacy weights return None; missing/corrupt referenced weights
        raise ValueError and never fall back to an unrelated legacy file.
        """
        payload = self.load_step(step)
        if payload is not None and "torch_weights_ref" in payload:
            return self.load_referenced_weights(step, payload["torch_weights_ref"])
        return self.load_legacy_weights_bytes(step)

    def load_legacy_weights_bytes(self, step: int) -> bytes | None:
        """Read only the fixed-name sidecar belonging to an unversioned payload."""
        if self.storage is not None:
            return self.storage.load(self._weights_key_for_step(step))
        path = self.weights_path_for_step(step)
        if not path.exists():
            return None
        return path.read_bytes()

    def delete_weights(self, step: int) -> bool:
        """Delete legacy and versioned weights for *step*, including orphans.

        Duplicate pruning is tolerated; cleanup must not overlap saves or restores.
        """
        step = validate_step_index(step, name="checkpoint step")
        pattern = re.compile(rf"step-{step:05d}\.weights(?:-[0-9a-f]{{32}})?\.pt")
        if self.storage is not None:
            prefix = self._scoped_key("checkpoints/")
            keys = self.storage.list_keys(f"{prefix}step-{step:05d}.weights")
            deleted = False
            for key in keys:
                if key.startswith(prefix) and pattern.fullmatch(key[len(prefix):]):
                    if not self.storage.delete(key):
                        if self.storage.exists(key):
                            raise OSError(f"Failed to delete checkpoint weights: {key}")
                        continue
                    deleted = True
            return deleted
        deleted = False
        for path in self.directory.glob(f"step-{step:05d}.weights*.pt"):
            if pattern.fullmatch(path.name):
                try:
                    path.unlink()
                except FileNotFoundError:
                    continue
                deleted = True
        return deleted

    # ── Load ─────────────────────────────────────────────────────────

    def latest_path(self) -> Path | None:
        steps = self.list_steps()
        return self.path_for_step(steps[-1]) if steps else None

    def load_latest(self) -> dict[str, Any] | None:
        """Return None only for an empty listing, never for a lost listed object."""
        steps = self.list_steps()
        if not steps:
            return None
        step = steps[-1]
        payload = self.load_step(step)
        if payload is None:
            raise ValueError(f"Resume failed: listed checkpoint for step {step} is missing")
        return payload

    def load_step(self, step: int) -> dict[str, Any] | None:
        if self.storage is not None:
            data = self.storage.load(self._key_for_step(step))
            if data is None:
                return None
        else:
            try:
                data = self.path_for_step(step).read_bytes()
            except FileNotFoundError:
                return None
        payload = json.loads(data.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Resume failed: checkpoint for step {step} must be a JSON object")
        return payload

    # ── List ──────────────────────────────────────────────────────────

    def list_steps(self) -> list[int]:
        steps: list[int] = []
        if self.storage is not None:
            keys = self.storage.list_keys(self._checkpoint_list_prefix())
            for key in keys:
                step = self._parse_checkpoint_step(key)
                if step is not None:
                    steps.append(step)
            return sorted(set(steps))
        for path in sorted(self.directory.glob("step-*.json")):
            step = self._parse_checkpoint_step(path.name)
            if step is not None:
                steps.append(step)
        return sorted(set(steps))

    # ── Delete ────────────────────────────────────────────────────────

    def delete_step(self, step: int) -> bool:
        """Delete a specific checkpoint and its weight sidecar. Returns True if JSON deleted."""
        deleted_json = False
        if self.storage is not None:
            deleted_json = self.storage.delete(self._key_for_step(step))
            if not deleted_json:
                # Some remote backends also return False on access/transport
                # errors. Never risk deleting weights of a still-live manifest.
                return False
        else:
            path = self.path_for_step(step)
            if path.exists():
                path.unlink()
                deleted_json = True
        self.delete_weights(step)
        return deleted_json

    def prune_keep_last(self, n: int = 3) -> list[int]:
        """Keep only the last *n* checkpoints, deleting older ones.

        Returns the list of checkpoint steps selected for deletion. Concurrent
        resumers may select and delete the same step; confirmed absence is
        treated as success, while a still-present checkpoint remains an error.
        """
        if n < 0:
            raise ValueError("n must be non-negative")
        steps = self.list_steps()
        if len(steps) <= n:
            return []
        to_delete = steps[:-n] if n else steps
        for step in to_delete:
            try:
                deleted = self.delete_step(step)
            except FileNotFoundError:
                deleted = False
            if not deleted:
                if self._checkpoint_step_exists(step):
                    raise OSError(f"Failed to delete checkpoint metadata for step {step}; weights retained")
                self.delete_weights(step)
        return to_delete

    def _checkpoint_step_exists(self, step: int) -> bool:
        if self.storage is not None:
            return self.storage.exists(self._key_for_step(step))
        try:
            self.path_for_step(step).stat()
        except FileNotFoundError:
            return False
        return True


@dataclass(slots=True)
class ResumeConfig:
    """Configuration for resuming a previously interrupted training run."""

    enabled: bool = True
    """Whether to attempt resuming from a checkpoint."""

    from_step: int | None = None
    """Specific step to resume from. If None, resumes from the latest."""

    prune_old: bool = True
    """Whether to prune old checkpoints after resuming."""

    keep_checkpoints: int = 3
    """Number of recent checkpoints to keep when pruning."""

    def latest_step_from(self, manager: CheckpointManager) -> int | None:
        """Determine the step to resume from, given a checkpoint manager.

        Explicit ``from_step`` requests fail loudly when the file is missing.
        Auto "latest" mode returns ``None`` when no checkpoints exist so a
        fresh run can start normally.
        """
        if not self.enabled:
            return None
        selected = self.from_step
        if selected is None:
            steps = manager.list_steps()
            if not steps:
                return None
            selected = steps[-1]
        if type(selected) is not int or selected < 0:
            raise ValueError("Resume failed: requested step must be a non-negative integer")
        data = manager.load_step(selected)
        if data is None:
            raise ValueError(f"Resume failed: checkpoint for step {selected} could not be loaded from {manager.directory}")
        # Accept legacy flat and current nested step fields, but require every
        # supplied identity to agree with the object actually selected.
        steps_in_payload = []
        if "step" in data:
            steps_in_payload.append(data["step"])
        state = data.get("state")
        if isinstance(state, dict) and "step" in state:
            steps_in_payload.append(state["step"])
        if not steps_in_payload or any(type(step) is not int or step != selected for step in steps_in_payload):
            raise ValueError(f"Resume failed: checkpoint step is missing, invalid or does not match selected step {selected}")
        return selected


def build_checkpoint_manager(
    directory: Path | str,
    *,
    storage: StorageBackend | None = None,
    storage_namespace: str = "",
) -> CheckpointManager:
    """Factory that builds a CheckpointManager with optional storage backend."""
    return CheckpointManager(
        directory=Path(directory),
        storage=storage,
        storage_namespace=storage_namespace,
    )


def default_memory_storage_prefix(directory: Path | str) -> str:
    """Derive a stable storage prefix from a local memory path.

    ``.../<experiment>/memory/records.jsonl`` → ``<experiment>/memory``.
    """
    path = Path(directory)
    parts = path.as_posix().strip("/").split("/")
    if len(parts) >= 3 and parts[-1] == "records.jsonl" and parts[-2] == "memory":
        return f"{parts[-3]}/memory"
    if len(parts) >= 2 and parts[-1] == "memory":
        return f"{parts[-2]}/memory"
    return path.as_posix().strip("/") or "memory"


def build_memory_storage(
    directory: Path | str,
    *,
    storage: StorageBackend | None = None,
    async_writes: bool = True,
    max_pending_writes: int = 1024,
    storage_prefix: str | None = None,
) -> Any:
    """Build an ExperimentMemory, preferring storage backend when available.

    Falls back to traditional file-based ExperimentMemory when no
    storage backend is provided.
    """
    from .core import ExperimentMemory

    if storage is not None:
        prefix = storage_prefix if storage_prefix is not None else default_memory_storage_prefix(directory)
        return StorageAwareExperimentMemory(
            storage=storage,
            prefix=prefix,
            async_writes=async_writes,
            max_pending_writes=max_pending_writes,
        )
    return ExperimentMemory(
        path=Path(directory),
        async_writes=async_writes,
        max_pending_writes=max_pending_writes,
    )


class StorageAwareExperimentMemory:
    """ExperimentMemory backed by a pluggable StorageBackend.

    Drop-in replacement for ExperimentMemory that routes all persistence
    through the storage backend abstraction instead of direct file I/O.
    """

    def __init__(
        self,
        storage: StorageBackend,
        *,
        prefix: str = "memory",
        async_writes: bool = False,
        max_pending_writes: int = 1024,
    ) -> None:
        self._storage = storage
        self._prefix = prefix.rstrip("/")
        self._meta_key = f"{self._prefix}/meta"
        self._counter = 0
        self._cache: list[dict[str, Any]] = []
        self.reload()

    def reload(self) -> int:
        """Rebuild the in-process cache from the storage backend.

        Returns the number of records loaded. Safe to call repeatedly; replaces
        the local cache with whatever is currently stored under the prefix.
        """
        keys = sorted(self._storage.list_keys(f"{self._prefix}/records/"))
        loaded: list[dict[str, Any]] = []
        record_prefix = f"{self._prefix}/records/"
        record_ids: list[int] = []
        for key in keys:
            obj = self._storage.load_json(key)
            if isinstance(obj, dict):
                loaded.append(obj)
            identifier = key.removeprefix(record_prefix)
            if identifier.endswith(".json"):
                identifier = identifier[:-5]
            if identifier.isdecimal():
                record_ids.append(int(identifier))
        self._cache = loaded
        self._counter = max(record_ids, default=-1) + 1
        return len(loaded)

    @property
    def path(self) -> str:
        """Logical memory location for manifests (storage prefix, not a local file)."""
        return f"storage://{self._prefix}"

    def append(self, record: Any) -> None:
        from dataclasses import asdict

        from .core import MemoryRecord
        payload = asdict(record) if isinstance(record, MemoryRecord) else record
        normalized = payload if isinstance(payload, dict) else asdict(payload)
        key = f"{self._prefix}/records/{self._counter:08d}"
        self._storage.save_json(key, normalized)
        self._cache.append(normalized)
        self._counter += 1

    def flush(self) -> None:
        pass  # Storage backend handles persistence synchronously

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> "StorageAwareExperimentMemory":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def records(self) -> list[dict[str, Any]]:
        import copy
        return copy.deepcopy(self._cache)

    def search(self, **filters: Any) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for record in self.records():
            matched = True
            for key, value in filters.items():
                if key in record:
                    if record[key] != value:
                        matched = False
                        break
                    continue
                if record.get("tags", {}).get(key) != value:
                    matched = False
                    break
            if matched:
                results.append(record)
        return results

    def outcomes(self, experiment: str | None = None) -> list[Any]:
        """Return de-duplicated mutation outcomes for retrieval/composition."""
        return [outcome for outcome, _record in self.outcomes_with_records(experiment=experiment)]

    def outcomes_with_records(self, experiment: str | None = None) -> list[tuple[Any, dict[str, Any]]]:
        """Return de-duplicated outcomes with their originating persisted records."""
        from .core import _outcomes_with_records

        return _outcomes_with_records(self.timeline(experiment=experiment))

    def best(self, metric: str, direction: str = "min") -> dict[str, Any] | None:
        records = [r for r in self.records() if metric in r.get("metrics", {})]
        if not records:
            return None
        reverse = direction == "max"
        return sorted(records, key=lambda r: r["metrics"][metric], reverse=reverse)[0]

    def last(self, experiment: str | None = None) -> dict[str, Any] | None:
        recs = self.records()
        if experiment is not None:
            recs = [r for r in recs if r.get("experiment") == experiment]
        if not recs:
            return None
        return recs[-1]

    def timeline(self, experiment: str | None = None) -> list[dict[str, Any]]:
        recs = self.records()
        if experiment is None:
            return recs
        return [r for r in recs if r.get("experiment") == experiment]

    def graph(self, experiment: str | None = None) -> Any:
        from .core import ExperimentMemory
        # Delegate graph construction to a temporary ExperimentMemory
        tmp = ExperimentMemory(Path("/dev/null"))
        tmp._records_cache = self.records()
        tmp._records_offset = 0
        tmp._records_inode = None
        return tmp.graph(experiment=experiment)

    def query_graph(self, **kwargs: Any) -> list[Any]:
        g = self.graph(experiment=kwargs.pop("experiment", None))
        if "relation" in kwargs:
            return cast(list[Any], g.find_edges(relation=kwargs["relation"]))
        return cast(list[Any], g.find_nodes(kind=kwargs.get("kind"), **{k: v for k, v in kwargs.items() if k not in {"kind"}}))

    def save_graph(self, path: str | Path | None = None, experiment: str | None = None) -> str | Path:
        """Persist the memory graph to the storage backend.

        Always writes ``{prefix}/graph`` to the backend. When ``path`` is set,
        also mirrors a local JSON copy. Returns a logical ``storage://…`` URI
        (string — ``Path`` would collapse ``://``) when no local path is given.
        """
        g = self.graph(experiment=experiment)
        payload = g.to_dict()
        self._storage.save_json(f"{self._prefix}/graph", payload)
        if path is None:
            return f"storage://{self._prefix}/graph"
        output_path = Path(path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        return output_path

    def load_graph(self, path: str | Path | None = None) -> "MemoryGraph":
        from .core import MemoryGraph

        if path is None:
            payload = self._storage.load_json(f"{self._prefix}/graph")
            if payload is None:
                raise FileNotFoundError(f"storage key missing: {self._prefix}/graph")
            return MemoryGraph.from_dict(payload)
        input_path = Path(path)
        return MemoryGraph.from_dict(json.loads(input_path.read_text(encoding="utf-8")))
