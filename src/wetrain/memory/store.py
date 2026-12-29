from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .core import MemoryGraph, MemoryGraphEdge, MemoryGraphNode
from .export import MemoryGraphExporter, MemoryVectorDocument
from .storage import StorageBackend


@dataclass(slots=True)
class MemoryStoreStats:
    node_count: int
    edge_count: int
    document_count: int


def memory_store_storage_key(experiment: str, *, prefix: str = "") -> str:
    """Canonical storage key for a SQLite memory-store sidecar."""
    name = experiment.strip().strip("/") or "run"
    base = f"{name}/memory-store.sqlite"
    prefix = prefix.strip().strip("/")
    return f"{prefix}/{base}" if prefix else base


class SQLiteMemoryStore:
    """Local graph/vector-document store used as a managed-store adapter prototype.

    The working copy is always a local SQLite file. Use :meth:`push_to_storage` /
    :meth:`pull_from_storage` to mirror bytes through a :class:`StorageBackend`.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def upsert_graph(self, graph: MemoryGraph) -> MemoryStoreStats:
        documents = MemoryGraphExporter(self.path.parent).vector_documents(graph)
        with self._connect() as connection:
            connection.executemany(
                """
                INSERT INTO memory_nodes(id, kind, attributes_json)
                VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    kind = excluded.kind,
                    attributes_json = excluded.attributes_json
                """,
                [
                    (node.id, node.kind, json.dumps(node.attributes, sort_keys=True))
                    for node in graph.nodes
                ],
            )
            connection.executemany(
                """
                INSERT INTO memory_edges(edge_key, source, target, relation, attributes_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(edge_key) DO UPDATE SET
                    source = excluded.source,
                    target = excluded.target,
                    relation = excluded.relation,
                    attributes_json = excluded.attributes_json
                """,
                [
                    (
                        f"{index}:{edge.source}:{edge.relation}:{edge.target}",
                        edge.source,
                        edge.target,
                        edge.relation,
                        json.dumps(edge.attributes, sort_keys=True),
                    )
                    for index, edge in enumerate(graph.edges)
                ],
            )
            connection.executemany(
                """
                INSERT INTO memory_documents(id, text, metadata_json)
                VALUES (?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    text = excluded.text,
                    metadata_json = excluded.metadata_json
                """,
                [
                    (document.id, document.text, json.dumps(document.metadata, sort_keys=True))
                    for document in documents
                ],
            )
        return self.stats()

    def stats(self) -> MemoryStoreStats:
        with self._connect() as connection:
            return MemoryStoreStats(
                node_count=self._count(connection, "memory_nodes"),
                edge_count=self._count(connection, "memory_edges"),
                document_count=self._count(connection, "memory_documents"),
            )

    def nodes(self, *, kind: str | None = None) -> list[MemoryGraphNode]:
        query = "SELECT id, kind, attributes_json FROM memory_nodes"
        params: tuple[Any, ...] = ()
        if kind is not None:
            query += " WHERE kind = ?"
            params = (kind,)
        query += " ORDER BY id"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            MemoryGraphNode(
                id=str(row["id"]),
                kind=str(row["kind"]),
                attributes=json.loads(str(row["attributes_json"])),
            )
            for row in rows
        ]

    def edges(self, *, relation: str | None = None) -> list[MemoryGraphEdge]:
        query = "SELECT source, target, relation, attributes_json FROM memory_edges"
        params: tuple[Any, ...] = ()
        if relation is not None:
            query += " WHERE relation = ?"
            params = (relation,)
        query += " ORDER BY source, relation, target"
        with self._connect() as connection:
            rows = connection.execute(query, params).fetchall()
        return [
            MemoryGraphEdge(
                source=str(row["source"]),
                target=str(row["target"]),
                relation=str(row["relation"]),
                attributes=json.loads(str(row["attributes_json"])),
            )
            for row in rows
        ]

    def graph(self) -> MemoryGraph:
        return MemoryGraph(nodes=self.nodes(), edges=self.edges())

    def search_documents(self, query: str, *, limit: int = 10) -> list[MemoryVectorDocument]:
        pattern = f"%{query}%"
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, text, metadata_json
                FROM memory_documents
                WHERE text LIKE ? OR metadata_json LIKE ?
                ORDER BY id
                LIMIT ?
                """,
                (pattern, pattern, limit),
            ).fetchall()
        return [
            MemoryVectorDocument(
                id=str(row["id"]),
                text=str(row["text"]),
                metadata=json.loads(str(row["metadata_json"])),
            )
            for row in rows
        ]

    def push_to_storage(self, storage: StorageBackend, key: str | None = None) -> str:
        """Upload the SQLite file bytes to a storage backend."""
        if not self.path.is_file():
            raise FileNotFoundError(f"SQLite memory store missing: {self.path}")
        storage_key = key or self.path.name
        return storage.save(storage_key, self.path.read_bytes())

    @classmethod
    def pull_from_storage(
        cls,
        storage: StorageBackend,
        key: str,
        path: str | Path,
    ) -> SQLiteMemoryStore:
        """Download a SQLite store from storage into ``path`` and open it."""
        data = storage.load(key)
        if data is None:
            raise FileNotFoundError(f"storage key missing: {key}")
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(data)
        return cls(output)

    def _init_schema(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS memory_nodes (
                    id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    attributes_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_edges (
                    edge_key TEXT PRIMARY KEY,
                    source TEXT NOT NULL,
                    target TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    attributes_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_documents (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    metadata_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memory_nodes_kind ON memory_nodes(kind);
                CREATE INDEX IF NOT EXISTS idx_memory_edges_relation ON memory_edges(relation);
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        return connection

    def _count(self, connection: sqlite3.Connection, table: str) -> int:
        row = connection.execute(f"SELECT COUNT(*) AS count FROM {table}").fetchone()
        return int(row["count"])
