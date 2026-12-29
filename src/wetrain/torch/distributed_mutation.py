"""Distributed mutation broadcast with cross-rank consistency verification.

This module extends the existing :class:`DecisionTransport` /
:class:`BroadcastDecision` mechanism with a consistency verification layer.
After each rank applies broadcast decisions, it hashes its graph and state
and compares across ranks. A mismatch triggers a diagnostic warning and
optionally a barrier-synced recovery.

The design is deliberately lightweight:
- No new transport protocol; it reuses the existing ``DecisionTransport``.
- Hashing is cheap (FNV-1a on sorted key-value pairs).
- Verification is opt-in via :class:`DistributedMutationConfig`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .distributed_decision import BroadcastDecision, DecisionTransport


def _fnv1a_hash(data: str) -> int:
    """FNV-1a 32-bit hash for quick consistency checks."""
    h = 0x811C9DC5
    for ch in data:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def _hash_dict(d: dict[str, Any], *, prefix: str = "") -> int:
    """Deterministic hash of a dict by sorting keys and hashing values."""
    parts: list[str] = []
    for key in sorted(d.keys()):
        value = d[key]
        if isinstance(value, dict):
            parts.append(f"{key}={_hash_dict(value)}")
        elif isinstance(value, (list, tuple)):
            parts.append(f"{key}={_hash_sequence(value)}")
        else:
            parts.append(f"{key}={value!r}")
    return _fnv1a_hash("|".join(parts))


def _hash_sequence(seq: list[Any] | tuple[Any, ...]) -> int:
    """Hash a sequence by hashing each element."""
    parts: list[str] = []
    for item in seq:
        if isinstance(item, dict):
            parts.append(str(_hash_dict(item)))
        elif isinstance(item, (list, tuple)):
            parts.append(str(_hash_sequence(item)))
        else:
            parts.append(repr(item))
    return _fnv1a_hash(",".join(parts))


@dataclass
class ConsistencyReport:
    """Result of a cross-rank consistency check."""

    consistent: bool
    """Whether all ranks agree on the mutation result."""

    local_hash: int
    """Hash computed on this rank."""

    reference_hash: int | None = None
    """Hash from the primary rank (None on primary before broadcast)."""

    mismatch_details: dict[str, Any] = field(default_factory=dict)
    """Details about which layers mismatched, if any."""

    rank: int = 0
    """This rank's index."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "consistent": self.consistent,
            "local_hash": self.local_hash,
            "reference_hash": self.reference_hash,
            "mismatch_details": self.mismatch_details,
            "rank": self.rank,
        }


@dataclass
class DistributedMutationConfig:
    """Configuration for distributed mutation consistency verification."""

    enabled: bool = True
    """Whether to verify consistency after mutation broadcasts."""

    verify_graph: bool = True
    """Include graph nodes in the consistency hash."""

    verify_state_layers: set[str] = field(
        default_factory=lambda: {"metrics", "optimization", "diagnostics"}
    )
    """Which state layers to include in the consistency hash."""

    on_mismatch: str = "warn"
    """Action on mismatch: 'warn' (log diagnostic) or 'error' (set status to error)."""

    barrier_after_verify: bool = True
    """Whether to barrier after verification to keep ranks in sync."""


class DistributedMutationBroadcast:
    """Verify that all ranks applied the same mutations identically.

    Usage (inside the orchestrator's distributed path)::

        broadcaster = DistributedMutationBroadcast(
            transport=transport,
            config=DistributedMutationConfig(),
        )
        # After applying decisions on all ranks:
        report = broadcaster.verify(graph, state)
        if not report.consistent:
            # Mismatch detected — diagnostics already recorded
            ...
    """

    def __init__(
        self,
        transport: DecisionTransport,
        config: DistributedMutationConfig | None = None,
    ) -> None:
        self.transport = transport
        self.config = config or DistributedMutationConfig()

    def compute_hash(self, graph: Any, state: Any) -> int:
        """Compute a deterministic hash of the current graph + state."""
        parts: list[str] = []

        if self.config.verify_graph:
            graph_hash = _hash_dict(graph.snapshot())
            parts.append(f"graph={graph_hash}")

        for layer_name in sorted(self.config.verify_state_layers):
            layer_data = getattr(state, layer_name, None)
            if layer_data is not None and isinstance(layer_data, Mapping):
                layer_hash = _hash_dict(dict(layer_data))
                parts.append(f"{layer_name}={layer_hash}")

        return _fnv1a_hash("|".join(parts))

    def verify(self, graph: Any, state: Any) -> ConsistencyReport:
        """Verify cross-rank consistency after mutation application.

        On the primary rank, compute the local hash and broadcast it.
        On replica ranks, compute the local hash and compare with the
        broadcast reference.
        """
        if not self.config.enabled or not self.transport.is_active():
            return ConsistencyReport(
                consistent=True,
                local_hash=0,
                reference_hash=None,
                rank=self._rank(state),
            )

        local_hash = self.compute_hash(graph, state)

        if self.transport.is_primary():
            # Broadcast the reference hash to all replicas
            reference_hash = local_hash
            self._broadcast_hash(reference_hash)
            report = ConsistencyReport(
                consistent=True,
                local_hash=local_hash,
                reference_hash=reference_hash,
                rank=self._rank(state),
            )
        else:
            # Receive the reference hash from primary
            reference_hash = self._receive_hash()
            consistent = local_hash == reference_hash
            mismatch_details: dict[str, Any] = {}
            if not consistent:
                mismatch_details = self._diagnose_mismatch(graph, state)
            report = ConsistencyReport(
                consistent=consistent,
                local_hash=local_hash,
                reference_hash=reference_hash,
                mismatch_details=mismatch_details,
                rank=self._rank(state),
            )
            if not consistent:
                self._handle_mismatch(report, state)

        if self.config.barrier_after_verify:
            self.transport.barrier()

        return report

    def _broadcast_hash(self, hash_value: int) -> None:
        """Broadcast the reference hash using the decision transport.

        We wrap the hash in a BroadcastDecision-like structure so it
        piggybacks on the existing transport without a new protocol.
        """
        # Use a special "consistency_hash" decision to piggyback
        hash_decision = BroadcastDecision(
            agent_index=-1,  # sentinel: not a real agent
            action="consistency_hash",
            reason="cross-rank consistency verification",
            payload={"hash": hash_value},
        )
        self.transport.broadcast_decisions([hash_decision])

    def _receive_hash(self) -> int:
        """Receive the reference hash from the primary rank."""
        decisions = self.transport.broadcast_decisions(None)
        for decision in decisions:
            if decision.action == "consistency_hash":
                return int(decision.payload.get("hash", 0))
        return 0  # No hash received — assume consistent

    def _diagnose_mismatch(self, graph: Any, state: Any) -> dict[str, Any]:
        """Identify which layers differ for diagnostic purposes."""
        details: dict[str, Any] = {}
        if self.config.verify_graph:
            details["graph_hash"] = _hash_dict(graph.snapshot())
        for layer_name in sorted(self.config.verify_state_layers):
            layer_data = getattr(state, layer_name, None)
            if layer_data is not None and isinstance(layer_data, Mapping):
                details[f"{layer_name}_hash"] = _hash_dict(dict(layer_data))
        return details

    def _handle_mismatch(self, report: ConsistencyReport, state: Any) -> None:
        """Handle a consistency mismatch based on config."""
        if self.config.on_mismatch == "error":
            state.status = "error"
            state.diagnostics["consistency_error"] = report.to_dict()
        else:
            state.diagnostics["consistency_warning"] = report.to_dict()

    @staticmethod
    def _rank(state: Any) -> int:
        runtime = getattr(state, "runtime", None)
        if isinstance(runtime, dict):
            return int(runtime.get("rank", 0))
        return 0
