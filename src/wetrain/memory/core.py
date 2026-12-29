from __future__ import annotations

import copy
import json
import queue
import threading
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .outcome import MutationOutcome


@dataclass(slots=True)
class MemoryRecord:
    experiment: str
    step: int
    metrics: dict[str, float]
    optimization: dict[str, float]
    representation: dict[str, float]
    runtime: dict[str, float | str]
    data: dict[str, float]
    diagnostics: dict[str, Any]
    graph: dict[str, dict[str, Any]]
    tags: dict[str, Any] = field(default_factory=dict)


def _record_timeline_id(record: Mapping[str, Any]) -> str:
    tags = record.get("tags", {})
    timeline_id = tags.get("timeline_id") if isinstance(tags, Mapping) else None
    return timeline_id if isinstance(timeline_id, str) and timeline_id else "legacy"


def _outcome_timeline_id(outcome: MutationOutcome) -> str:
    timeline_id = outcome.timeline_id
    return timeline_id if isinstance(timeline_id, str) and timeline_id else "legacy"


def _outcomes_with_records(
    records: Sequence[dict[str, Any]],
    *,
    experiment: str | None = None,
) -> list[tuple[MutationOutcome, dict[str, Any]]]:
    """Parse mutation evidence once per experiment timeline and retain its source."""
    results: list[tuple[MutationOutcome, dict[str, Any]]] = []
    seen: set[tuple[str, str, str]] = set()
    for record in records:
        experiment_name = str(record.get("experiment", ""))
        if experiment is not None and experiment_name != experiment:
            continue
        diagnostics = record.get("diagnostics", {})
        if not isinstance(diagnostics, Mapping):
            continue
        payloads = diagnostics.get("mutation_outcomes", [])
        if not isinstance(payloads, list):
            payloads = []
        latest = diagnostics.get("latest_mutation_outcome")
        if isinstance(latest, dict):
            payloads = [*payloads, latest]
        for payload in payloads:
            if not isinstance(payload, dict):
                continue
            try:
                outcome = MutationOutcome.from_dict(payload)
            except (KeyError, TypeError, ValueError):
                continue
            scoped_id = (experiment_name, _outcome_timeline_id(outcome), outcome.outcome_id)
            if scoped_id in seen:
                continue
            seen.add(scoped_id)
            results.append((outcome, record))
    return results


@dataclass(slots=True)
class MemoryGraphNode:
    id: str
    kind: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MemoryGraphEdge:
    source: str
    target: str
    relation: str
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class MemoryGraph:
    nodes: list[MemoryGraphNode] = field(default_factory=list)
    edges: list[MemoryGraphEdge] = field(default_factory=list)

    def node_ids(self, kind: str | None = None) -> list[str]:
        return [node.id for node in self.nodes if kind is None or node.kind == kind]

    def find_nodes(self, kind: str | None = None, **attributes: Any) -> list[MemoryGraphNode]:
        return [
            node
            for node in self.nodes
            if (kind is None or node.kind == kind)
            and all(node.attributes.get(key) == value for key, value in attributes.items())
        ]

    def edges_for(self, node_id: str, relation: str | None = None) -> list[MemoryGraphEdge]:
        return [
            edge
            for edge in self.edges
            if (edge.source == node_id or edge.target == node_id)
            and (relation is None or edge.relation == relation)
        ]

    def find_edges(
        self,
        relation: str | None = None,
        *,
        source: str | None = None,
        target: str | None = None,
    ) -> list[MemoryGraphEdge]:
        return [
            edge
            for edge in self.edges
            if (relation is None or edge.relation == relation)
            and (source is None or edge.source == source)
            and (target is None or edge.target == target)
        ]

    def neighbors(
        self,
        node_id: str,
        *,
        relation: str | None = None,
        direction: str = "both",
    ) -> list[MemoryGraphNode]:
        node_by_id = {node.id: node for node in self.nodes}
        neighbor_ids: list[str] = []
        for edge in self.edges:
            if relation is not None and edge.relation != relation:
                continue
            if direction in {"out", "both"} and edge.source == node_id:
                neighbor_ids.append(edge.target)
            if direction in {"in", "both"} and edge.target == node_id:
                neighbor_ids.append(edge.source)
        return [node_by_id[item] for item in neighbor_ids if item in node_by_id]

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [asdict(node) for node in self.nodes],
            "edges": [asdict(edge) for edge in self.edges],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MemoryGraph":
        return cls(
            nodes=[
                MemoryGraphNode(
                    id=str(node["id"]),
                    kind=str(node["kind"]),
                    attributes=dict(node.get("attributes", {})),
                )
                for node in payload.get("nodes", [])
            ],
            edges=[
                MemoryGraphEdge(
                    source=str(edge["source"]),
                    target=str(edge["target"]),
                    relation=str(edge["relation"]),
                    attributes=dict(edge.get("attributes", {})),
                )
                for edge in payload.get("edges", [])
            ],
        )


@dataclass
class ExperimentMemory:
    """Append-only local memory for experiment lineage and retrieval."""

    path: Path
    async_writes: bool = False
    max_pending_writes: int = 1024
    _write_queue: queue.Queue[str | None] | None = field(default=None, init=False, repr=False)
    _writer: threading.Thread | None = field(default=None, init=False, repr=False)
    _writer_error: BaseException | None = field(default=None, init=False, repr=False)
    _file_lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _closed: bool = field(default=False, init=False, repr=False)
    _records_cache: list[dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    _records_offset: int = field(default=0, init=False, repr=False)
    _records_inode: int | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("", encoding="utf-8")

    def append(self, record: MemoryRecord) -> None:
        if self._closed:
            raise ValueError("ExperimentMemory is closed.")
        self._raise_writer_error()
        line = json.dumps(asdict(record), sort_keys=True) + "\n"
        if not self.async_writes:
            self._append_line(line)
            return
        self._ensure_writer()
        assert self._write_queue is not None
        self._write_queue.put(line)

    def flush(self) -> None:
        if self._write_queue is not None:
            self._write_queue.join()
        self._raise_writer_error()

    def close(self) -> None:
        if self._closed:
            return
        flush_error: Exception | None = None
        try:
            self.flush()
        except Exception as exc:  # noqa: BLE001
            flush_error = exc
        if self._write_queue is not None and self._writer is not None:
            self._write_queue.put(None)
            self._write_queue.join()
            self._writer.join()
        self._closed = True
        if flush_error is not None:
            raise flush_error
        self._raise_writer_error()

    def __enter__(self) -> "ExperimentMemory":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def records(self) -> list[dict[str, Any]]:
        self.flush()
        with self._file_lock:
            if not self.path.exists():
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.path.write_text("", encoding="utf-8")
                self._records_cache.clear()
                self._records_offset = 0
                self._records_inode = None
                return []

            stat_result = self.path.stat()
            file_size = stat_result.st_size
            file_inode = stat_result.st_ino
            if self._records_inode is not None and file_inode != self._records_inode:
                self._records_cache.clear()
                self._records_offset = 0
            self._records_inode = file_inode

            if file_size < self._records_offset:
                self._records_cache.clear()
                self._records_offset = 0

            if file_size > self._records_offset:
                with self.path.open("rb") as handle:
                    handle.seek(self._records_offset)
                    payload = handle.read(file_size - self._records_offset)
                # A JSONL record is complete only after its terminating newline.
                # Keep a partial tail at the current offset so a later append can
                # finish the same record without losing the already-read prefix.
                last_newline = payload.rfind(b"\n")
                if last_newline >= 0:
                    complete_payload = payload[:last_newline]
                    lines = complete_payload.split(b"\n")
                    parsed = [
                        json.loads(line.decode("utf-8"))
                        for line in lines
                        if line.strip()
                    ]
                    # Parse the entire complete prefix before mutating either the
                    # cache or cursor. A malformed full line remains retryable.
                    self._records_cache.extend(parsed)
                    self._records_offset += last_newline + 1

            return copy.deepcopy(self._records_cache)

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

    def best(self, metric: str, direction: str = "min") -> dict[str, Any] | None:
        records = [record for record in self.records() if metric in record.get("metrics", {})]
        if not records:
            return None
        reverse = direction == "max"
        return sorted(records, key=lambda item: item["metrics"][metric], reverse=reverse)[0]

    def last(self, experiment: str | None = None) -> dict[str, Any] | None:
        records = self.records()
        if experiment is not None:
            records = [record for record in records if record.get("experiment") == experiment]
        if not records:
            return None
        return records[-1]

    def timeline(self, experiment: str | None = None) -> list[dict[str, Any]]:
        records = self.records()
        if experiment is None:
            return records
        return [record for record in records if record.get("experiment") == experiment]

    def outcomes(self, experiment: str | None = None) -> list[MutationOutcome]:
        """Return de-duplicated mutation outcomes persisted with state records."""

        return [outcome for outcome, _record in self.outcomes_with_records(experiment=experiment)]

    def outcomes_with_records(
        self,
        experiment: str | None = None,
    ) -> list[tuple[MutationOutcome, dict[str, Any]]]:
        """Return each de-duplicated outcome with its originating state record.

        The originating record carries the task profile and runtime context that
        existed when the outcome first entered experiment memory. This keeps
        cross-task recommendation evidence attached to the task that produced it.
        """

        return _outcomes_with_records(self.timeline(experiment=experiment))

    def graph(self, experiment: str | None = None) -> MemoryGraph:
        records = self.timeline(experiment=experiment)
        nodes: dict[str, MemoryGraphNode] = {}
        edges: list[MemoryGraphEdge] = []
        seen_outcomes: set[tuple[str, str, str]] = set()
        seen_timeline_edges: set[tuple[str, str]] = set()
        seen_timeline_step_edges: set[tuple[str, str]] = set()
        timelines_by_step: dict[tuple[str, int], set[str]] = {}
        for record in records:
            key = (str(record.get("experiment", "unknown")), int(record.get("step", 0)))
            timelines_by_step.setdefault(key, set()).add(_record_timeline_id(record))

        def add_node(node_id: str, node_kind: str, **attributes: Any) -> None:
            if node_id not in nodes:
                nodes[node_id] = MemoryGraphNode(id=node_id, kind=node_kind, attributes=dict(attributes))
                return
            nodes[node_id].attributes.update(attributes)

        for record in records:
            experiment_name = str(record.get("experiment", "unknown"))
            step = int(record.get("step", 0))
            timeline_id = _record_timeline_id(record)
            experiment_id = f"experiment:{experiment_name}"
            timeline_suffix = (
                f":timeline:{timeline_id}"
                if len(timelines_by_step[(experiment_name, step)]) > 1
                else ""
            )
            step_id = f"{experiment_id}:step:{step}{timeline_suffix}"
            timeline_node_id = f"{experiment_id}:timeline:{timeline_id}"
            add_node(experiment_id, "experiment", name=experiment_name)
            add_node(timeline_node_id, "timeline", timeline_id=timeline_id)
            add_node(
                step_id,
                "step",
                step=step,
                status=record.get("tags", {}).get("status"),
                timeline_id=timeline_id,
            )
            timeline_edge = (experiment_id, timeline_node_id)
            if timeline_edge not in seen_timeline_edges:
                seen_timeline_edges.add(timeline_edge)
                edges.append(MemoryGraphEdge(source=experiment_id, target=timeline_node_id, relation="has_timeline"))
            timeline_step_edge = (timeline_node_id, step_id)
            if timeline_step_edge not in seen_timeline_step_edges:
                seen_timeline_step_edges.add(timeline_step_edge)
                edges.append(MemoryGraphEdge(source=timeline_node_id, target=step_id, relation="has_step"))
            edges.append(MemoryGraphEdge(source=experiment_id, target=step_id, relation="has_step"))

            for metric_name, metric_value in record.get("metrics", {}).items():
                metric_id = f"{step_id}:metric:{metric_name}"
                add_node(metric_id, "metric", name=metric_name, value=metric_value)
                edges.append(MemoryGraphEdge(source=step_id, target=metric_id, relation="observed_metric"))

            for node_name, node_payload in record.get("graph", {}).items():
                graph_node_id = f"{experiment_id}:graph:{node_name}"
                add_node(
                    graph_node_id,
                    "graph_node",
                    name=node_name,
                    kind=node_payload.get("kind"),
                    config=node_payload.get("config", {}),
                )
                edges.append(MemoryGraphEdge(source=step_id, target=graph_node_id, relation="contains_graph_node"))

            diagnostics = record.get("diagnostics", {})
            outcomes = diagnostics.get("mutation_outcomes", [])
            if not isinstance(outcomes, list):
                outcomes = []
            latest = diagnostics.get("latest_mutation_outcome")
            if isinstance(latest, dict):
                outcomes = [*outcomes, latest]
            for index, payload in enumerate(outcomes):
                if not isinstance(payload, dict):
                    continue
                try:
                    outcome = MutationOutcome.from_dict(payload)
                except (KeyError, TypeError, ValueError):
                    continue
                scoped_outcome_id = (
                    experiment_name,
                    _outcome_timeline_id(outcome),
                    outcome.outcome_id,
                )
                if scoped_outcome_id in seen_outcomes:
                    continue
                seen_outcomes.add(scoped_outcome_id)
                context_id = f"{step_id}:context:{outcome.outcome_id}"
                outcome_id = f"{step_id}:outcome:{outcome.outcome_id}:{index}"
                add_node(context_id, "context", **dict(outcome.context or {}))
                add_node(outcome_id, "outcome", **outcome.to_dict())
                edges.append(MemoryGraphEdge(source=step_id, target=context_id, relation="has_context"))
                edges.append(MemoryGraphEdge(source=context_id, target=outcome_id, relation="produced_outcome"))

        return MemoryGraph(nodes=list(nodes.values()), edges=edges)

    def query_graph(
        self,
        *,
        experiment: str | None = None,
        kind: str | None = None,
        relation: str | None = None,
        **attributes: Any,
    ) -> Sequence[MemoryGraphNode | MemoryGraphEdge]:
        graph = self.graph(experiment=experiment)
        if relation is not None:
            return graph.find_edges(relation=relation)
        return graph.find_nodes(kind=kind, **attributes)

    def save_graph(self, path: str | Path | None = None, experiment: str | None = None) -> Path:
        output_path = Path(path) if path is not None else self.path.parent / "graph.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        graph = self.graph(experiment=experiment)
        output_path.write_text(json.dumps(graph.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
        return output_path

    def load_graph(self, path: str | Path | None = None) -> MemoryGraph:
        input_path = Path(path) if path is not None else self.path.parent / "graph.json"
        return MemoryGraph.from_dict(json.loads(input_path.read_text(encoding="utf-8")))

    def _ensure_writer(self) -> None:
        if self._writer is not None:
            return
        self._write_queue = queue.Queue(maxsize=max(1, self.max_pending_writes))
        self._writer = threading.Thread(
            target=self._write_loop,
            name=f"wetrain-memory-writer:{self.path.name}",
            daemon=True,
        )
        self._writer.start()

    def _write_loop(self) -> None:
        assert self._write_queue is not None
        while True:
            line = self._write_queue.get()
            try:
                if line is None:
                    return
                self._append_line(line)
            except BaseException as exc:  # noqa: BLE001
                self._writer_error = exc
            finally:
                self._write_queue.task_done()

    def _append_line(self, line: str) -> None:
        with self._file_lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)

    def _raise_writer_error(self) -> None:
        if self._writer_error is None:
            return
        error = self._writer_error
        self._writer_error = None
        raise RuntimeError("ExperimentMemory async writer failed.") from error
