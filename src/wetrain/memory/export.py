from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .core import MemoryGraph, MemoryGraphEdge, MemoryGraphNode


@dataclass(slots=True)
class MemoryVectorDocument:
    id: str
    text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class MemoryGraphExternalExport:
    cypher_path: Path
    vector_documents_path: Path


class MemoryGraphExporter:
    """Export memory graphs into common graph/vector-store interchange files."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)

    def export(self, graph: MemoryGraph) -> MemoryGraphExternalExport:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        cypher_path = self.output_dir / "graph.cypher"
        vector_documents_path = self.output_dir / "vector-documents.jsonl"
        cypher_path.write_text(self.to_cypher(graph), encoding="utf-8")
        vector_documents_path.write_text(self.to_vector_jsonl(graph), encoding="utf-8")
        return MemoryGraphExternalExport(
            cypher_path=cypher_path,
            vector_documents_path=vector_documents_path,
        )

    def to_cypher(self, graph: MemoryGraph) -> str:
        statements: list[str] = [
            "// WeTrain memory graph export",
            "CREATE CONSTRAINT wetrain_node_id IF NOT EXISTS FOR (n:WeTrainNode) REQUIRE n.id IS UNIQUE;",
        ]
        for node in graph.nodes:
            labels = f"WeTrainNode:{_cypher_identifier(node.kind, title=True)}"
            statements.append(
                f"MERGE (n:{labels} {{id: {_cypher_string(node.id)}}}) "
                f"SET n.kind = {_cypher_string(node.kind)}, "
                f"n.attributes_json = {_cypher_string(json.dumps(node.attributes, sort_keys=True))};"
            )
        for edge in graph.edges:
            relation = _cypher_identifier(edge.relation, title=False).upper()
            statements.append(
                f"MATCH (source:WeTrainNode {{id: {_cypher_string(edge.source)}}}), "
                f"(target:WeTrainNode {{id: {_cypher_string(edge.target)}}}) "
                f"MERGE (source)-[r:{relation}]->(target) "
                f"SET r.relation = {_cypher_string(edge.relation)}, "
                f"r.attributes_json = {_cypher_string(json.dumps(edge.attributes, sort_keys=True))};"
            )
        return "\n".join(statements) + "\n"

    def to_vector_jsonl(self, graph: MemoryGraph) -> str:
        documents = self.vector_documents(graph)
        return "".join(json.dumps(document.to_dict(), sort_keys=True) + "\n" for document in documents)

    def vector_documents(self, graph: MemoryGraph) -> list[MemoryVectorDocument]:
        node_docs = [self._node_document(node) for node in graph.nodes]
        edge_docs = [self._edge_document(edge) for edge in graph.edges]
        return node_docs + edge_docs

    def _node_document(self, node: MemoryGraphNode) -> MemoryVectorDocument:
        attributes_text = _attributes_text(node.attributes)
        text = f"{node.kind} node {node.id}"
        if attributes_text:
            text = f"{text}: {attributes_text}"
        return MemoryVectorDocument(
            id=f"node:{node.id}",
            text=text,
            metadata={
                "document_type": "memory_graph_node",
                "node_id": node.id,
                "kind": node.kind,
                "attributes": dict(node.attributes),
            },
        )

    def _edge_document(self, edge: MemoryGraphEdge) -> MemoryVectorDocument:
        attributes_text = _attributes_text(edge.attributes)
        text = f"{edge.relation} edge from {edge.source} to {edge.target}"
        if attributes_text:
            text = f"{text}: {attributes_text}"
        return MemoryVectorDocument(
            id=f"edge:{edge.source}:{edge.relation}:{edge.target}",
            text=text,
            metadata={
                "document_type": "memory_graph_edge",
                "source": edge.source,
                "target": edge.target,
                "relation": edge.relation,
                "attributes": dict(edge.attributes),
            },
        )


def _attributes_text(attributes: dict[str, Any]) -> str:
    parts: list[str] = []
    for key, value in sorted(attributes.items()):
        if isinstance(value, (dict, list)):
            rendered = json.dumps(value, sort_keys=True)
        else:
            rendered = str(value)
        parts.append(f"{key}={rendered}")
    return ", ".join(parts)


def _cypher_identifier(value: str, *, title: bool) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z_]+", "_", value).strip("_") or "Unknown"
    if cleaned[0].isdigit():
        cleaned = f"_{cleaned}"
    return "".join(part.capitalize() for part in cleaned.split("_")) if title else cleaned


def _cypher_string(value: str) -> str:
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"
