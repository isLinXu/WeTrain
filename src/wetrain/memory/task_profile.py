"""Portable task descriptors used for cross-experiment recommendations."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

from ..core.goal import Goal
from ..core.graph import Graph


@dataclass(slots=True)
class TaskProfile:
    """A compact, serializable description of a training task.

    Plural component fields preserve composite graphs, including repeated
    component kinds. Singular fields remain available for older consumers.
    """

    primary_metric: str = "loss"
    direction: str = "min"
    model_kind: str | None = None
    dataset_kind: str | None = None
    optimizer_name: str | None = None
    scheduler_name: str | None = None
    model_kinds: tuple[str, ...] = ()
    dataset_kinds: tuple[str, ...] = ()
    optimizer_names: tuple[str, ...] = ()
    scheduler_names: tuple[str, ...] = ()
    graph_kinds: tuple[str, ...] = ()
    graph_edges: tuple[str, ...] | None = None
    tags: dict[str, str] = field(default_factory=dict)
    backend_name: str | None = None

    @classmethod
    def from_graph_and_goal(
        cls,
        graph: Graph,
        goal: Goal,
        *,
        tags: dict[str, str] | None = None,
        backend_name: str | None = None,
    ) -> "TaskProfile":
        nodes = graph.snapshot()
        model_kinds = _component_values(
            nodes,
            "model",
            field="type",
            fallbacks=("architecture", "arch", "model_type"),
            fallback_to_kind=True,
        )
        dataset_kinds = _component_values(
            nodes,
            "dataset",
            field="type",
            fallback_to_kind=True,
        )
        optimizer_names = _component_values(nodes, "optimizer", field="name")
        scheduler_names = _component_values(nodes, "optimizer", field="scheduler")
        return cls(
            primary_metric=goal.primary_metric,
            direction=goal.direction,
            model_kind=model_kinds[0] if model_kinds else None,
            dataset_kind=dataset_kinds[0] if dataset_kinds else None,
            optimizer_name=optimizer_names[0] if optimizer_names else None,
            scheduler_name=scheduler_names[0] if scheduler_names else None,
            model_kinds=model_kinds,
            dataset_kinds=dataset_kinds,
            optimizer_names=optimizer_names,
            scheduler_names=scheduler_names,
            graph_kinds=tuple(sorted({str(node.get("kind", "unknown")) for node in nodes.values()})),
            graph_edges=_graph_edge_signatures(graph, nodes),
            tags=dict(tags or {}),
            backend_name=backend_name,
        )

    def similarity(self, other: "TaskProfile") -> float:
        """Return a transparent [0, 1] profile similarity score."""

        comparisons = (
            self.primary_metric == other.primary_metric,
            self.direction == other.direction,
        )
        component_scores = (
            _component_similarity(self.model_kinds, self.model_kind, other.model_kinds, other.model_kind),
            _component_similarity(self.dataset_kinds, self.dataset_kind, other.dataset_kinds, other.dataset_kind),
            _component_similarity(
                self.optimizer_names, self.optimizer_name, other.optimizer_names, other.optimizer_name
            ),
            _component_similarity(
                self.scheduler_names, self.scheduler_name, other.scheduler_names, other.scheduler_name
            ),
        )
        graph_union = set(self.graph_kinds) | set(other.graph_kinds)
        graph_kind_score = len(set(self.graph_kinds) & set(other.graph_kinds)) / len(graph_union) if graph_union else 1.0
        if self.graph_edges is not None and other.graph_edges is not None:
            edge_score = _multiset_jaccard(self.graph_edges, other.graph_edges, empty_score=1.0)
            graph_score = (graph_kind_score + edge_score) / 2.0
        else:
            # Profiles written before graph edge signatures only describe node
            # kinds, so retain their historical graph similarity contribution.
            graph_score = graph_kind_score
        tag_keys = set(self.tags) | set(other.tags)
        tag_score = sum(self.tags.get(key) == other.tags.get(key) for key in tag_keys) / len(tag_keys) if tag_keys else 1.0
        task_scores: list[bool | float] = [*comparisons, *component_scores]
        if self.backend_name is not None and other.backend_name is not None:
            task_scores.append(self.backend_name == other.backend_name)
        task_score = sum(task_scores) / len(task_scores)
        return (task_score + graph_score + tag_score) / 3.0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for name in _TUPLE_FIELDS:
            payload[name] = list(getattr(self, name))
        if self.graph_edges is not None:
            payload["graph_edges"] = list(self.graph_edges)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TaskProfile":
        values = dict(payload)
        for name in _TUPLE_FIELDS:
            values[name] = tuple(values.get(name) or ())
        if "graph_edges" in values and values["graph_edges"] is not None:
            values["graph_edges"] = tuple(values["graph_edges"])
        values["tags"] = dict(values.get("tags") or {})
        return cls(**values)


_TUPLE_FIELDS = (
    "model_kinds",
    "dataset_kinds",
    "optimizer_names",
    "scheduler_names",
    "graph_kinds",
)


def _component_values(
    nodes: dict[str, dict[str, Any]],
    kind: str,
    *,
    field: str,
    fallbacks: tuple[str, ...] = (),
    fallback_to_kind: bool = False,
) -> tuple[str, ...]:
    """Return a stable multiset of component descriptors from graph nodes."""

    values: list[str] = []
    for node in nodes.values():
        if node.get("kind") != kind:
            continue
        config = node.get("config", {})
        if not isinstance(config, Mapping):
            config = {}
        value = _configured_name(config, field)
        if value is None:
            for fallback in fallbacks:
                value = _configured_name(config, fallback)
                if value is not None:
                    break
        if value is None and fallback_to_kind:
            raw_kind = node.get("kind")
            value = str(raw_kind) if raw_kind is not None else None
        if value is not None:
            values.append(value)
    return tuple(sorted(values))


def _configured_name(config: Mapping[str, Any], field: str) -> str | None:
    value = config.get(field)
    if isinstance(value, Mapping):
        value = next((value[key] for key in ("name", "type", "_target_") if value.get(key) is not None), None)
    return str(value) if value is not None else None


def _graph_edge_signatures(graph: Graph, nodes: dict[str, dict[str, Any]]) -> tuple[str, ...]:
    """Describe typed graph relationships without relying on insertion order."""

    signatures = []
    for edge in graph.edges:
        source = _graph_node_descriptor(nodes.get(edge.source, {}))
        target = _graph_node_descriptor(nodes.get(edge.target, {}))
        signatures.append(f"{source} -{edge.edge_type}-> {target}")
    return tuple(sorted(signatures))


def _graph_node_descriptor(node: Mapping[str, Any]) -> str:
    kind_value = node.get("kind", "unknown")
    kind = str(kind_value)
    config = node.get("config", {})
    if not isinstance(config, Mapping):
        config = {}

    fields: tuple[str, ...]
    if kind == "model":
        fields = ("type", "architecture", "arch", "model_type")
    elif kind == "dataset":
        fields = ("type", "dataset_type")
    elif kind == "optimizer":
        fields = ("name", "type")
    else:
        fields = ("type", "name")
    descriptor = next((name for field_name in fields if (name := _configured_name(config, field_name))), kind)
    return f"{kind}:{descriptor}"


def _component_similarity(
    left_values: tuple[str, ...],
    left_legacy: str | None,
    right_values: tuple[str, ...],
    right_legacy: str | None,
) -> float:
    """Compare component multisets, falling back to legacy singular values."""

    left = Counter(left_values or ((left_legacy,) if left_legacy is not None else ()))
    right = Counter(right_values or ((right_legacy,) if right_legacy is not None else ()))
    return _multiset_jaccard(left, right, empty_score=0.0)


def _multiset_jaccard(left: Counter[str] | tuple[str, ...], right: Counter[str] | tuple[str, ...], *, empty_score: float) -> float:
    left_counts = left if isinstance(left, Counter) else Counter(left)
    right_counts = right if isinstance(right, Counter) else Counter(right)
    union_size = sum((left_counts | right_counts).values())
    if union_size == 0:
        return empty_score
    return sum((left_counts & right_counts).values()) / union_size
