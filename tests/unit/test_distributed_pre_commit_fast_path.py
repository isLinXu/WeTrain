"""Unit tests for DistributedPreCommitBarrier.fast_flag_consensus."""

from __future__ import annotations

from wetrain.governance.distributed_pre_commit import (
    DistributedPreCommitBarrier,
    InMemoryCollectiveGroup,
    SingleProcessBackend,
)
from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy


class _FastFlagBackend(SingleProcessBackend):
    def __init__(self, remote_veto: bool) -> None:
        self._remote_veto = remote_veto
        self.called = False

    def all_reduce_veto_flag(self, local_veto: bool) -> bool:
        self.called = True
        return bool(local_veto or self._remote_veto)


def test_fast_flag_consensus_prefers_all_reduce_fast_path() -> None:
    backend = _FastFlagBackend(remote_veto=True)
    barrier = DistributedPreCommitBarrier(PreCommitGate(PreCommitGatePolicy.for_rlvr()), backend=backend)
    assert barrier.fast_flag_consensus(False) is True
    assert backend.called is True
    assert barrier.summary()["decisions_count"] == 1
    assert barrier.summary()["rejected_count"] == 1


def test_fast_flag_consensus_falls_back_to_all_gather_objects() -> None:
    group = InMemoryCollectiveGroup(world_size=2)
    b0 = DistributedPreCommitBarrier(PreCommitGate(PreCommitGatePolicy.for_rlvr()), backend=group.rank_backend(0))
    b1 = DistributedPreCommitBarrier(PreCommitGate(PreCommitGatePolicy.for_rlvr()), backend=group.rank_backend(1))
    group.rank_backend(0).stage_local_object(0)
    group.rank_backend(1).stage_local_object(1)
    assert b0.fast_flag_consensus(False) is True
    assert b1.fast_flag_consensus(True) is True
