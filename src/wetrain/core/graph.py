from __future__ import annotations

from collections import deque
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(slots=True)
class GraphNode:
    """A lightweight typed node in the mutable training graph."""

    name: str
    kind: str
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class GraphEdge:
    """A directed edge between two graph nodes, representing a dependency.

    Attributes:
        source: Name of the source (upstream) node.
        target: Name of the target (downstream) node.
        edge_type: Semantic type of the dependency (e.g. "feeds", "controls", "monitors").
        weight: Optional numeric weight for the edge (default 1.0).
        metadata: Optional metadata dict for edge annotations.
    """

    source: str
    target: str
    edge_type: str = "feeds"
    weight: float = 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Graph:
    """A mutable registry of training graph nodes and edges.

    Edges represent directed dependencies between nodes, enabling:
    - Dependency inference (what does a node affect?)
    - Impact analysis (what nodes are affected by a change?)
    - Topological ordering for mutation application
    """

    nodes: dict[str, GraphNode] = field(default_factory=dict)
    edges: list[GraphEdge] = field(default_factory=list)
    _outgoing: dict[str, list[GraphEdge]] = field(default_factory=dict, init=False, repr=False)
    _incoming: dict[str, list[GraphEdge]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        """Rebuild adjacency indexes from existing edges (e.g. after deserialization)."""
        for edge in self.edges:
            self._outgoing.setdefault(edge.source, []).append(edge)
            self._incoming.setdefault(edge.target, []).append(edge)

    def add_node(self, node: GraphNode) -> "Graph":
        self.nodes[node.name] = node
        return self

    def clear(self) -> "Graph":
        """Remove all nodes and edges, keeping adjacency indexes consistent."""
        self.nodes.clear()
        self.edges.clear()
        self._outgoing.clear()
        self._incoming.clear()
        return self

    def clone(self) -> "Graph":
        """Deep-copy nodes and full edges, rebuilding adjacency indexes.

        Node configs and edge metadata share one deepcopy memo so references
        within the graph stay consistent while the copy is isolated from the
        original. Derived indexes are rebuilt from the copied edge list.
        """
        nodes, edges = deepcopy((self.nodes, self.edges))
        return Graph(nodes=nodes, edges=edges)

    def add_edge(self, edge: GraphEdge) -> "Graph":
        """Add a directed edge between two nodes.

        Raises:
            ValueError: If source or target node does not exist.
        """
        if edge.source not in self.nodes:
            raise ValueError(f"Source node '{edge.source}' does not exist in graph.")
        if edge.target not in self.nodes:
            raise ValueError(f"Target node '{edge.target}' does not exist in graph.")
        self.edges.append(edge)
        self._outgoing.setdefault(edge.source, []).append(edge)
        self._incoming.setdefault(edge.target, []).append(edge)
        return self

    def get(self, name: str) -> GraphNode:
        return self.nodes[name]

    def mutate_node(self, node_name: str, **config: Any) -> GraphNode:
        node = self.get(node_name)
        node.config.update(config)
        return node

    def dependents(self, node_name: str) -> list[str]:
        """Return names of nodes that directly depend on the given node.

        A node B depends on node A if there is an edge A → B.
        """
        return [edge.target for edge in self._outgoing.get(node_name, [])]

    def dependencies(self, node_name: str) -> list[str]:
        """Return names of nodes that the given node directly depends on.

        A node A depends on node B if there is an edge B → A.
        """
        return [edge.source for edge in self._incoming.get(node_name, [])]

    def transitive_dependents(self, node_name: str) -> list[str]:
        """Return names of all nodes transitively dependent on the given node.

        Uses BFS to find all reachable nodes via forward edges.
        """
        visited: set[str] = set()
        queue: deque[str] = deque([node_name])
        while queue:
            current = queue.popleft()
            for dep in self.dependents(current):
                if dep not in visited:
                    visited.add(dep)
                    queue.append(dep)
        return sorted(visited)

    def topological_order(self) -> list[str]:
        """Return node names in topological order based on edges.

        Nodes with no incoming edges come first. If the graph contains
        cycles, raises ValueError.
        """
        in_degree: dict[str, int] = {
            name: len(self._incoming.get(name, [])) for name in self.nodes
        }

        queue: deque[str] = deque(name for name, degree in in_degree.items() if degree == 0)
        order: list[str] = []

        while queue:
            name = queue.popleft()
            order.append(name)
            for dep in self.dependents(name):
                in_degree[dep] -= 1
                if in_degree[dep] == 0:
                    queue.append(dep)

        if len(order) != len(self.nodes):
            raise ValueError("Graph contains a cycle; topological order is undefined.")
        return order

    def edges_for(self, node_name: str) -> list[GraphEdge]:
        """Return all edges involving the given node (as source or target)."""
        outgoing = self._outgoing.get(node_name, [])
        incoming = self._incoming.get(node_name, [])
        return list(outgoing + incoming)

    def remove_edge(self, source: str, target: str) -> None:
        """Remove all edges from source to target."""
        self.edges = [e for e in self.edges if not (e.source == source and e.target == target)]
        if source in self._outgoing:
            self._outgoing[source] = [
                e for e in self._outgoing[source] if not (e.target == target)
            ]
            if not self._outgoing[source]:
                del self._outgoing[source]
        if target in self._incoming:
            self._incoming[target] = [
                e for e in self._incoming[target] if not (e.source == source)
            ]
            if not self._incoming[target]:
                del self._incoming[target]

    def snapshot(self) -> dict[str, dict[str, Any]]:
        """Return the compact node/adjacency view used by reports and APIs.

        Checkpoint payloads pair this view with :meth:`checkpoint_state` to keep
        full edge semantics without changing this widely consumed mapping.
        """
        return {
            name: {
                "kind": node.kind,
                "config": dict(node.config),
                "dependencies": self.dependencies(name),
                "dependents": self.dependents(name),
            }
            for name, node in self.nodes.items()
        }

    def checkpoint_state(self) -> dict[str, Any]:
        """Return the versioned edge records needed to restore checkpoint semantics.

        ``snapshot()`` remains the compact node/adjacency view used by APIs and
        reports. Checkpoints persist this companion record so edge type, weight,
        metadata, parallel-edge order, and duplicate edges survive JSON round trips.
        """
        return {
            "schema_version": 1,
            "edges": [asdict(edge) for edge in self.edges],
        }
