"""Distributed fault-tolerance tests using an in-memory ForeignCollective.

Verifies fail-closed behavior under communication failure, metric divergence,
writeback contract drift, and single-rank native exceptions without requiring
PyTorch or multi-GPU hardware.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from wetrain import AgentDecision, BaseAgent, Experiment, InterventionPolicy
from wetrain.governance.capabilities import LearningRateBinding


class _InMemoryCollectiveGroup:
    """Thread-safe in-memory collective with optional fault injection."""

    def __init__(self, world_size: int, *, fail_on_call: int | None = None) -> None:
        self.world_size = world_size
        self.fail_on_call = fail_on_call
        self._barrier = threading.Barrier(world_size, timeout=5.0)
        self._lock = threading.Lock()
        self._slots: list[Any] = [None] * world_size
        self._broadcast_value: Any = None
        self._call_count = 0

    def rank_view(self, rank: int) -> _RankCollective:
        return _RankCollective(self, rank)

    def _maybe_inject_fault(self) -> None:
        with self._lock:
            idx = self._call_count
        if self.fail_on_call is not None and idx >= self.fail_on_call:
            raise TimeoutError(f"injected collective timeout at call {idx}")

    def all_gather(self, rank: int, value: Any) -> list[Any]:
        self._barrier.wait()
        self._maybe_inject_fault()
        self._slots[rank] = deepcopy(value)
        self._barrier.wait()
        result = deepcopy(self._slots)
        self._barrier.wait()
        if rank == 0:
            with self._lock:
                self._call_count += 1
        self._barrier.wait()
        return result

    def broadcast(self, rank: int, value: Any, src: int = 0) -> Any:
        self._barrier.wait()
        self._maybe_inject_fault()
        if rank == src:
            self._broadcast_value = deepcopy(value)
        self._barrier.wait()
        result = deepcopy(self._broadcast_value)
        self._barrier.wait()
        if rank == 0:
            with self._lock:
                self._call_count += 1
        self._barrier.wait()
        return result


class _RankCollective:
    def __init__(self, group: _InMemoryCollectiveGroup, rank: int) -> None:
        self._group = group
        self._rank = rank

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._group.world_size

    def all_gather_object(self, value: Any) -> list[Any]:
        return self._group.all_gather(self._rank, value)

    def broadcast_object(self, value: Any, *, src: int = 0) -> Any:
        return self._group.broadcast(self._rank, value, src=src)


class _HalveLRAgent(BaseAgent):
    name = "halve-lr"

    def observe(self, state: Any) -> None:
        self._lr = state.learning_rate

    def decide(self, graph: Any, state: Any) -> AgentDecision | None:
        if state.step == 1 and state.learning_rate is not None:
            return AgentDecision(
                action="adjust_learning_rate",
                reason="halve lr",
                payload={"learning_rate": float(state.learning_rate) * 0.5},
            )
        return None

    def apply(self, graph: Any, mutations: Any, decision: AgentDecision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])


def _build_adapter(
    tmp_path: Path,
    collective: _RankCollective,
    lr_box: dict[str, float],
    *,
    apply_learning_rate: bool = True,
) -> Any:
    binding = LearningRateBinding(
        read=lambda: lr_box["lr"],
        write=lambda val: lr_box.__setitem__("lr", float(val)),
        target="box.lr",
    )
    return (
        Experiment("dist-fault-test", artifact_dir=tmp_path / f"rank-{collective.rank}", enable_checkpoints=False)
        .model("m", w=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=5)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, min_lr=1e-4, max_lr=1.0))
        .agent(_HalveLRAgent())
        .foreign_adapter(
            learning_rate_binding=binding,
            apply_learning_rate=apply_learning_rate,
            distributed_collective=collective,
        )
    )


def test_collective_timeout_latches_all_ranks_fail_closed(tmp_path: Path) -> None:
    group = _InMemoryCollectiveGroup(world_size=2, fail_on_call=1)
    boxes = [{"lr": 0.1}, {"lr": 0.1}]
    adapters = [_build_adapter(tmp_path, group.rank_view(r), boxes[r]) for r in range(2)]

    def worker(rank: int) -> str | None:
        try:
            adapters[rank].report_step({"loss": 1.0}, step=1)
        except RuntimeError as exc:
            return str(exc)
        return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        errors = list(pool.map(worker, [0, 1]))

    assert all(err is not None and "failed; training must stop" in err for err in errors)
    for rank, adapter in enumerate(adapters):
        assert adapter.bridge.state.status == "failed"
        assert adapter.bridge.state.diagnostics.get("mutation_recovery_required") is True
        assert "distributed_sync_error" in adapter.bridge.state.diagnostics
        assert boxes[rank]["lr"] == 0.1  # no partial write-back occurred
        # Subsequent steps must remain rejected until framework recovery rebuilds adapter.
        with pytest.raises(RuntimeError, match="recovery is required"):
            adapter.report_step({"loss": 0.9}, step=2)


def test_metric_divergence_without_reducer_fails_closed_all_ranks(tmp_path: Path) -> None:
    group = _InMemoryCollectiveGroup(world_size=2)
    boxes = [{"lr": 0.1}, {"lr": 0.1}]
    adapters = [_build_adapter(tmp_path, group.rank_view(r), boxes[r]) for r in range(2)]

    def worker(rank: int) -> str | None:
        try:
            # Rank 0 reports 1.0, Rank 1 reports 2.0 with no reducer configured.
            adapters[rank].report_step({"loss": float(rank + 1)}, step=1)
        except RuntimeError as exc:
            return str(exc)
        return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        errors = list(pool.map(worker, [0, 1]))

    assert all(err is not None and "distributed metrics differ across ranks" in err for err in errors)
    assert all(box["lr"] == 0.1 for box in boxes)


def test_writeback_contract_mismatch_prevents_partial_writes(tmp_path: Path) -> None:
    group = _InMemoryCollectiveGroup(world_size=2)
    boxes = [{"lr": 0.1}, {"lr": 0.1}]
    # Rank 0 enables LR writeback, Rank 1 disables it -> contract mismatch must abort before writeback.
    adapters = [
        _build_adapter(tmp_path, group.rank_view(0), boxes[0], apply_learning_rate=True),
        _build_adapter(tmp_path, group.rank_view(1), boxes[1], apply_learning_rate=False),
    ]

    def worker(rank: int) -> str | None:
        try:
            adapters[rank].report_step({"loss": 1.0}, step=1)
        except RuntimeError as exc:
            return str(exc)
        return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        errors = list(pool.map(worker, [0, 1]))

    assert all(err is not None and "write-back configuration differs" in err for err in errors)
    assert boxes[0]["lr"] == 0.1
    assert boxes[1]["lr"] == 0.1


def test_native_training_session_propagates_single_rank_exception(tmp_path: Path) -> None:
    group = _InMemoryCollectiveGroup(world_size=2)
    boxes = [{"lr": 0.1}, {"lr": 0.1}]
    adapters = [_build_adapter(tmp_path, group.rank_view(r), boxes[r]) for r in range(2)]

    def worker(rank: int) -> tuple[str | None, str]:
        err_msg = None
        try:
            with adapters[rank].native_training_session():
                adapters[rank].report_step({"loss": 1.0}, step=1)
                if rank == 1:
                    raise ValueError("rank-1 OOM or NaN")
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)
        return err_msg, adapters[rank].bridge.state.status

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(worker, [0, 1]))

    # Rank 0 must observe Rank 1's failure and mark itself failed.
    assert results[0][0] is not None and "rank 1" in results[0][0]
    assert results[1][0] is not None and "rank-1 OOM or NaN" in results[1][0]
    assert results[0][1] == "failed"
    assert results[1][1] == "failed"
    assert all(a.bridge.state.diagnostics.get("mutation_recovery_required") is True for a in adapters)
