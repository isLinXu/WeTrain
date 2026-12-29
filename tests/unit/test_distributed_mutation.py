"""Unit tests for distributed mutation broadcast with consistency verification."""
from __future__ import annotations

import pytest

from wetrain import (
    ConsistencyReport,
    DistributedMutationBroadcast,
    DistributedMutationConfig,
    Graph,
    GraphNode,
    TrainingState,
)
from wetrain.torch.distributed_decision import BroadcastDecision, DecisionTransport


class FakeTransport:
    """Simulate a multi-rank decision transport for testing."""

    def __init__(self, *, is_active: bool = True, is_primary: bool = True) -> None:
        self._is_active = is_active
        self._is_primary = is_primary
        self._sent: list[BroadcastDecision] = []
        self._received: list[BroadcastDecision] = []
        self._barrier_count: int = 0

    def is_active(self) -> bool:
        return self._is_active

    def is_primary(self) -> bool:
        return self._is_primary

    def broadcast_decisions(
        self, decisions: list[BroadcastDecision] | None
    ) -> list[BroadcastDecision]:
        if decisions is not None:
            self._sent = list(decisions)
        return list(self._received)

    def barrier(self) -> None:
        self._barrier_count += 1


class FakeReplicaTransport(FakeTransport):
    """Replica transport that receives what the primary sent."""

    def __init__(self, primary: FakeTransport) -> None:
        super().__init__(is_active=True, is_primary=False)
        self._primary = primary

    def broadcast_decisions(
        self, decisions: list[BroadcastDecision] | None
    ) -> list[BroadcastDecision]:
        # Replica receives what primary sent
        return list(self._primary._sent)


def graph() -> Graph:
    return Graph().add_node(GraphNode(name="optimizer", kind="optimizer", config={"learning_rate": 0.1}))


def state(**overrides) -> TrainingState:
    defaults = {
        "step": 5,
        "status": "running",
        "metrics": {"loss": 1.0},
        "optimization": {"learning_rate": 0.1},
        "learning_rate": 0.1,
    }
    defaults.update(overrides)
    return TrainingState(**defaults)


# ── Hashing ──────────────────────────────────────────────────────────────


class TestHashing:
    def test_fnv1a_deterministic(self) -> None:
        from wetrain.torch.distributed_mutation import _fnv1a_hash
        assert _fnv1a_hash("hello") == _fnv1a_hash("hello")

    def test_fnv1a_different_inputs(self) -> None:
        from wetrain.torch.distributed_mutation import _fnv1a_hash
        assert _fnv1a_hash("hello") != _fnv1a_hash("world")

    def test_hash_dict_deterministic(self) -> None:
        from wetrain.torch.distributed_mutation import _hash_dict
        d1 = {"a": 1, "b": 2}
        d2 = {"b": 2, "a": 1}  # different order
        assert _hash_dict(d1) == _hash_dict(d2)

    def test_hash_dict_different_values(self) -> None:
        from wetrain.torch.distributed_mutation import _hash_dict
        assert _hash_dict({"a": 1}) != _hash_dict({"a": 2})

    def test_hash_dict_nested(self) -> None:
        from wetrain.torch.distributed_mutation import _hash_dict
        d = {"outer": {"inner": 42}}
        result = _hash_dict(d)
        assert isinstance(result, int)

    def test_hash_sequence(self) -> None:
        from wetrain.torch.distributed_mutation import _hash_sequence
        assert _hash_sequence([1, 2, 3]) == _hash_sequence([1, 2, 3])
        assert _hash_sequence([1, 2]) != _hash_sequence([1, 3])


# ── DistributedMutationConfig ────────────────────────────────────────────


class TestDistributedMutationConfig:
    def test_defaults(self) -> None:
        config = DistributedMutationConfig()
        assert config.enabled is True
        assert config.verify_graph is True
        assert "metrics" in config.verify_state_layers
        assert config.on_mismatch == "warn"

    def test_custom_layers(self) -> None:
        config = DistributedMutationConfig(verify_state_layers={"optimization"})
        assert config.verify_state_layers == {"optimization"}


# ── ConsistencyReport ───────────────────────────────────────────────────


class TestConsistencyReport:
    def test_to_dict(self) -> None:
        report = ConsistencyReport(consistent=True, local_hash=123, rank=0)
        d = report.to_dict()
        assert d["consistent"] is True
        assert d["local_hash"] == 123
        assert d["rank"] == 0

    def test_mismatch_details(self) -> None:
        report = ConsistencyReport(
            consistent=False,
            local_hash=123,
            reference_hash=456,
            mismatch_details={"graph_hash": 789},
            rank=1,
        )
        assert report.mismatch_details["graph_hash"] == 789


# ── DistributedMutationBroadcast ────────────────────────────────────────


class TestDistributedMutationBroadcast:
    def test_compute_hash_includes_graph(self) -> None:
        transport = FakeTransport()
        broadcaster = DistributedMutationBroadcast(transport)
        g = graph()
        s = state()
        h1 = broadcaster.compute_hash(g, s)
        # Mutate graph and verify hash changes
        g.mutate_node("optimizer", learning_rate=0.01)
        h2 = broadcaster.compute_hash(g, s)
        assert h1 != h2

    def test_compute_hash_includes_state_layers(self) -> None:
        transport = FakeTransport()
        broadcaster = DistributedMutationBroadcast(transport)
        g = graph()
        s1 = state(metrics={"loss": 1.0})
        s2 = state(metrics={"loss": 0.5})
        h1 = broadcaster.compute_hash(g, s1)
        h2 = broadcaster.compute_hash(g, s2)
        assert h1 != h2

    def test_compute_hash_excludes_graph_when_disabled(self) -> None:
        transport = FakeTransport()
        config = DistributedMutationConfig(verify_graph=False)
        broadcaster = DistributedMutationBroadcast(transport, config=config)
        g = graph()
        s = state()
        h1 = broadcaster.compute_hash(g, s)
        g.mutate_node("optimizer", learning_rate=0.01)
        h2 = broadcaster.compute_hash(g, s)
        # Hash should be the same since graph is excluded
        assert h1 == h2

    def test_verify_primary_returns_consistent(self) -> None:
        transport = FakeTransport(is_active=True, is_primary=True)
        broadcaster = DistributedMutationBroadcast(transport)
        g = graph()
        s = state()
        report = broadcaster.verify(g, s)
        assert report.consistent is True
        assert report.local_hash == report.reference_hash

    def test_verify_replica_consistent(self) -> None:
        primary_transport = FakeTransport(is_active=True, is_primary=True)
        replica_transport = FakeReplicaTransport(primary_transport)

        g = graph()
        s = state()

        # Primary computes and broadcasts
        primary_broadcaster = DistributedMutationBroadcast(primary_transport)
        _primary_report = primary_broadcaster.verify(g, s)

        # Replica verifies with same state
        replica_broadcaster = DistributedMutationBroadcast(replica_transport)
        replica_report = replica_broadcaster.verify(g, s)
        assert replica_report.consistent is True

    def test_verify_replica_mismatch_warns(self) -> None:
        primary_transport = FakeTransport(is_active=True, is_primary=True)
        replica_transport = FakeReplicaTransport(primary_transport)

        g_primary = graph()
        s_primary = state(metrics={"loss": 1.0})

        # Primary computes and broadcasts
        primary_broadcaster = DistributedMutationBroadcast(primary_transport)
        _primary_report = primary_broadcaster.verify(g_primary, s_primary)

        # Replica has different state (mismatch)
        g_replica = graph()
        s_replica = state(metrics={"loss": 0.5})  # different!
        replica_broadcaster = DistributedMutationBroadcast(replica_transport)
        replica_report = replica_broadcaster.verify(g_replica, s_replica)
        assert replica_report.consistent is False
        assert "consistency_warning" in s_replica.diagnostics

    def test_verify_replica_mismatch_error_mode(self) -> None:
        primary_transport = FakeTransport(is_active=True, is_primary=True)
        replica_transport = FakeReplicaTransport(primary_transport)

        g_primary = graph()
        s_primary = state(metrics={"loss": 1.0})

        primary_broadcaster = DistributedMutationBroadcast(primary_transport)
        _primary_report = primary_broadcaster.verify(g_primary, s_primary)

        g_replica = graph()
        s_replica = state(metrics={"loss": 0.5})
        config = DistributedMutationConfig(on_mismatch="error")
        replica_broadcaster = DistributedMutationBroadcast(replica_transport, config=config)
        replica_report = replica_broadcaster.verify(g_replica, s_replica)
        assert replica_report.consistent is False
        assert s_replica.status == "error"
        assert "consistency_error" in s_replica.diagnostics

    def test_verify_noop_when_not_active(self) -> None:
        transport = FakeTransport(is_active=False)
        broadcaster = DistributedMutationBroadcast(transport)
        g = graph()
        s = state()
        report = broadcaster.verify(g, s)
        assert report.consistent is True
        assert report.local_hash == 0

    def test_verify_noop_when_disabled(self) -> None:
        transport = FakeTransport(is_active=True)
        config = DistributedMutationConfig(enabled=False)
        broadcaster = DistributedMutationBroadcast(transport, config=config)
        g = graph()
        s = state()
        report = broadcaster.verify(g, s)
        assert report.consistent is True

    def test_barrier_called_after_verify(self) -> None:
        transport = FakeTransport(is_active=True, is_primary=True)
        config = DistributedMutationConfig(barrier_after_verify=True)
        broadcaster = DistributedMutationBroadcast(transport, config=config)
        g = graph()
        s = state()
        broadcaster.verify(g, s)
        assert transport._barrier_count == 1

    def test_barrier_not_called_when_disabled(self) -> None:
        transport = FakeTransport(is_active=True, is_primary=True)
        config = DistributedMutationConfig(barrier_after_verify=False)
        broadcaster = DistributedMutationBroadcast(transport, config=config)
        g = graph()
        s = state()
        broadcaster.verify(g, s)
        assert transport._barrier_count == 0

    def test_diagnose_mismatch_includes_layers(self) -> None:
        primary_transport = FakeTransport(is_active=True, is_primary=True)
        replica_transport = FakeReplicaTransport(primary_transport)

        g_primary = graph()
        s_primary = state(metrics={"loss": 1.0})
        primary_broadcaster = DistributedMutationBroadcast(primary_transport)
        primary_broadcaster.verify(g_primary, s_primary)

        g_replica = graph()
        s_replica = state(metrics={"loss": 0.5})
        replica_broadcaster = DistributedMutationBroadcast(replica_transport)
        report = replica_broadcaster.verify(g_replica, s_replica)
        assert report.consistent is False
        # Should have diagnostic details about which layers differ
        assert len(report.mismatch_details) > 0
