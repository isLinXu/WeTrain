"""Distributed + async Agent integration tests using an in-memory ForeignCollective.

Verifies that when rank 0 runs an asynchronous background agent worker inside
``ForeignTrainerAdapter``, all ranks agree on governed write-backs, staleness
drops, clean shutdown, and checkpoint-safe gating.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any

from wetrain import AgentDecision, BaseAgent, Experiment, InterventionPolicy
from wetrain.governance.capabilities import LearningRateBinding


class _BarrierCollectiveGroup:
    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size, timeout=5.0)
        self._slots: list[Any] = [None] * world_size
        self._broadcast_value: Any = None

    def rank_view(self, rank: int) -> _RankView:
        return _RankView(self, rank)

    def all_gather(self, rank: int, value: Any) -> list[Any]:
        self._barrier.wait()
        self._slots[rank] = deepcopy(value)
        self._barrier.wait()
        result = deepcopy(self._slots)
        self._barrier.wait()
        return result

    def broadcast(self, rank: int, value: Any, src: int = 0) -> Any:
        self._barrier.wait()
        if rank == src:
            self._broadcast_value = deepcopy(value)
        self._barrier.wait()
        result = deepcopy(self._broadcast_value)
        self._barrier.wait()
        return result


class _RankView:
    def __init__(self, group: _BarrierCollectiveGroup, rank: int) -> None:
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


class _ControlledAsyncLRAgent(BaseAgent):
    name = "dist-async-lr"

    def __init__(self, *, gate: threading.Event | None = None, factor: float = 0.5) -> None:
        super().__init__()
        self.gate = gate
        self.factor = factor
        self.started = threading.Event()
        self.completed = threading.Event()

    def observe(self, state: Any) -> None:
        self._lr = state.learning_rate

    def decide(self, graph: Any, state: Any) -> AgentDecision | None:
        self.started.set()
        if self.gate is not None:
            self.gate.wait(timeout=3.0)
        self.completed.set()
        if state.learning_rate is None:
            return None
        return AgentDecision(
            action="adjust_learning_rate",
            reason="distributed async lr decay",
            payload={"learning_rate": float(state.learning_rate) * self.factor},
        )

    def apply(self, graph: Any, mutations: Any, decision: AgentDecision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])


def _make_adapter(
    tmp_path: Path,
    collective: _RankView,
    lr_box: dict[str, float],
    agent: BaseAgent,
    *,
    max_staleness: int | None = None,
    enable_checkpoints: bool = False,
) -> Any:
    binding = LearningRateBinding(
        read=lambda: lr_box["lr"],
        write=lambda val: lr_box.__setitem__("lr", float(val)),
        target="box.lr",
    )
    return (
        Experiment(
            "dist-async-exp",
            artifact_dir=tmp_path / f"rank-{collective.rank}",
            enable_checkpoints=enable_checkpoints,
        )
        .model("m", w=1.0)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, min_lr=1e-4, max_lr=1.0))
        .async_agents(
            enabled=True,
            decision_interval=1,
            max_pending_states=1,
            max_staleness=max_staleness,
            drain_on_shutdown=True,
        )
        .agent(agent)
        .foreign_adapter(
            learning_rate_binding=binding,
            distributed_collective=collective,
        )
    )


def test_distributed_async_agent_broadcasts_governed_lr_to_all_ranks(tmp_path: Path) -> None:
    group = _BarrierCollectiveGroup(world_size=2)
    boxes = [{"lr": 0.1}, {"lr": 0.1}]
    agents = [_ControlledAsyncLRAgent(factor=0.5), _ControlledAsyncLRAgent(factor=0.5)]
    adapters = [_make_adapter(tmp_path, group.rank_view(r), boxes[r], agents[r]) for r in range(2)]

    def step_all(step: int, loss: float) -> None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda r: adapters[r].report_step({"loss": loss}, step=step), [0, 1]))

    # Step 1 submits async decision on rank 0; rank 1 never starts a local worker.
    step_all(1, 1.0)
    assert agents[0].completed.wait(timeout=2.0)
    assert not agents[1].started.is_set()
    time.sleep(0.01)

    # Step 2 drains rank 0's async outcome and broadcasts the governed mutation to both ranks.
    step_all(2, 0.9)
    assert boxes[0]["lr"] == 0.05
    assert boxes[1]["lr"] == 0.05
    assert adapters[0].bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    assert adapters[1].bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}

    for adapter in adapters:
        adapter.finish()
    assert adapters[0].bridge._active_async_agent_worker is None
    assert adapters[1].bridge._active_async_agent_worker is None


def test_distributed_async_agent_staleness_drop_keeps_ranks_consistent(tmp_path: Path) -> None:
    group = _BarrierCollectiveGroup(world_size=2)
    boxes = [{"lr": 0.1}, {"lr": 0.1}]
    gate = threading.Event()
    agents = [_ControlledAsyncLRAgent(gate=gate, factor=0.5), _ControlledAsyncLRAgent(factor=0.5)]
    adapters = [
        _make_adapter(tmp_path, group.rank_view(r), boxes[r], agents[r], max_staleness=1)
        for r in range(2)
    ]

    def step_all(step: int, loss: float, *, run_agents: bool = True) -> None:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(
                pool.map(
                    lambda r: adapters[r].report_step({"loss": loss}, step=step, run_agents=run_agents),
                    [0, 1],
                )
            )

    step_all(1, 1.0, run_agents=True)
    assert agents[0].started.wait(timeout=2.0)
    # Advance to step 3 without queuing newer tasks while step 1 decision is blocked.
    step_all(2, 0.9, run_agents=False)
    step_all(3, 0.8, run_agents=False)
    gate.set()
    assert agents[0].completed.wait(timeout=2.0)
    time.sleep(0.01)

    # Step 4 drains the stale step-1 outcome (lag=3 > max_staleness=1) and drops it on all ranks.
    step_all(4, 0.7, run_agents=True)
    assert boxes[0]["lr"] == 0.1
    assert boxes[1]["lr"] == 0.1
    assert adapters[0].bridge.intervention_tracker.counts == {}
    assert adapters[1].bridge.intervention_tracker.counts == {}

    for adapter in adapters:
        adapter.finish()


def test_distributed_async_required_checkpoint_fails_closed_while_worker_busy(tmp_path: Path) -> None:
    group = _BarrierCollectiveGroup(world_size=2)
    boxes = [{"lr": 0.1}, {"lr": 0.1}]
    gate = threading.Event()
    agents = [_ControlledAsyncLRAgent(gate=gate, factor=0.5), _ControlledAsyncLRAgent(factor=0.5)]
    adapters = [
        _make_adapter(tmp_path, group.rank_view(r), boxes[r], agents[r], enable_checkpoints=True)
        for r in range(2)
    ]

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(
                pool.map(
                    lambda r: adapters[r].report_step({"loss": 1.0}, step=1, save_checkpoint=False),
                    [0, 1],
                )
            )
        assert agents[0].started.wait(timeout=2.0)

        # While rank 0's async worker is still in-flight, required sidecar publish must fail closed on all ranks.
        def try_publish(rank: int) -> str | None:
            try:
                adapters[rank].publish_checkpoint(step=1, required=True)
            except RuntimeError as exc:
                return str(exc)
            return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            errors = list(pool.map(try_publish, [0, 1]))

        assert all(err is not None and "checkpoint-publish failed" in err for err in errors)
        assert all(a.bridge.state.status == "failed" for a in adapters)
    finally:
        gate.set()
        for adapter in adapters:
            adapter.bridge.close_async_agents(wait=False)
