"""Multi-rank consensus barrier for Pre-Commit Gate decisions.

In multi-GPU / multi-node training (DDP, FSDP, Megatron-LM, DeepSpeed, verl),
if Rank 0 rejects a toxic step and rolls back while other ranks proceed with
``optim_step``, weights diverge or NCCL collectives deadlock.

``DistributedPreCommitBarrier`` solves this cleanly:
1. Gathers step metrics across all ranks (``max`` for risk metrics such as
   ``grad_norm``, ``kl``, ``loss``; logical-OR for any non-finite value;
   ``mean`` for other scalar metrics).
2. Runs ``PreCommitGate.evaluate()`` authoritatively on Rank 0.
3. Broadcasts one immutable :class:`DistributedPreCommitDecision` (including
   ``commit``, ``should_rollback``, ``safe_anchor_path``, and optional
   governed ``new_lr``) to every rank so all ranks take the exact same action.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Protocol

from wetrain.governance._metrics import metric_float, scalar_metrics
from wetrain.governance.pre_commit_gate import PreCommitDecision, PreCommitGate

DEFAULT_RISK_MAX_METRICS: frozenset[str] = frozenset(
    {
        "grad_norm",
        "global_grad_norm",
        "grad-norm",
        "kl",
        "kl_loss",
        "dpo/kl_penalty",
        "actor/kl",
        "actor/kl_loss",
        "loss",
    }
)


class CollectiveBackend(Protocol):
    """Minimal collective interface required for multi-rank pre-commit consensus."""

    @property
    def rank(self) -> int: ...

    @property
    def world_size(self) -> int: ...

    def all_gather_objects(self, obj: Any) -> list[Any]: ...

    def broadcast_object(self, obj: Any, *, src: int = 0) -> Any: ...


class SingleProcessBackend:
    """Zero-dependency single-process collective backend (rank=0, world_size=1)."""

    @property
    def rank(self) -> int:
        return 0

    @property
    def world_size(self) -> int:
        return 1

    def all_gather_objects(self, obj: Any) -> list[Any]:
        return [obj]

    def broadcast_object(self, obj: Any, *, src: int = 0) -> Any:
        del src
        return obj


class InMemoryCollectiveGroup:
    """Thread-free deterministic multi-rank group for offline testing & simulation.

    Each rank obtains a view via ``group.rank_backend(rank)``; callers supply all
    ranks' local metrics via :meth:`evaluate_all_ranks` or use the shared group
    buffer in lockstep.
    """

    def __init__(self, world_size: int) -> None:
        if world_size <= 0:
            raise ValueError("world_size must be > 0")
        self.world_size = int(world_size)
        self._gathered: list[Any] = [None] * self.world_size
        self._broadcast_payload: Any = None

    def rank_backend(self, rank: int) -> _InMemoryRankBackend:
        if not (0 <= rank < self.world_size):
            raise ValueError(f"rank must be in [0, {self.world_size - 1}], got {rank}")
        return _InMemoryRankBackend(self, rank)


class _InMemoryRankBackend:
    def __init__(self, group: InMemoryCollectiveGroup, rank: int) -> None:
        self._group = group
        self._rank = rank

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._group.world_size

    def stage_local_object(self, obj: Any) -> None:
        self._group._gathered[self._rank] = obj

    def all_gather_objects(self, obj: Any) -> list[Any]:
        self._group._gathered[self._rank] = obj
        return list(self._group._gathered)

    def broadcast_object(self, obj: Any, *, src: int = 0) -> Any:
        if self._rank == src:
            self._group._broadcast_payload = obj
        return self._group._broadcast_payload


class TorchDistributedBackend:
    """Lazy ``torch.distributed`` collective backend for real multi-GPU runs."""

    def __init__(self, group: Any = None) -> None:
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed must be initialized before creating TorchDistributedBackend")
        self._dist = dist
        self._group = group

    @property
    def rank(self) -> int:
        return int(self._dist.get_rank(group=self._group))

    @property
    def world_size(self) -> int:
        return int(self._dist.get_world_size(group=self._group))

    def all_gather_objects(self, obj: Any) -> list[Any]:
        out: list[Any] = [None] * self.world_size
        self._dist.all_gather_object(out, obj, group=self._group)
        return out

    def broadcast_object(self, obj: Any, *, src: int = 0) -> Any:
        box = [obj if self.rank == src else None]
        self._dist.broadcast_object_list(box, src=src, group=self._group)
        return box[0]

    def all_reduce_veto_flag(self, local_veto: bool) -> bool:
        """Zero-pickle single-scalar MAX ``all_reduce`` consensus for a boolean veto flag.

        Eliminates Python pickle/GIL overhead observed in ``all_gather_object`` at
        larger world sizes (e.g. ``W=32``) when only binary agree/veto consensus is needed.
        """
        import torch

        device = None
        if self._dist.get_backend(group=self._group) == "nccl" and torch.cuda.is_available():
            device = torch.device("cuda", torch.cuda.current_device())
        flag = torch.tensor([1 if local_veto else 0], dtype=torch.int32, device=device)
        self._dist.all_reduce(flag, op=self._dist.ReduceOp.MAX, group=self._group)
        return bool(int(flag.item()) != 0)


@dataclass(slots=True)
class DistributedPreCommitDecision:
    """Cluster-wide synchronized Pre-Commit Gate decision broadcast to all ranks."""

    step: int
    world_size: int
    commit: bool
    should_rollback: bool
    should_save_anchor: bool
    safe_anchor_path: str | None
    safe_anchor_step: int | None
    reason: str
    triggers: list[str] = field(default_factory=list)
    any_rank_non_finite: bool = False
    failing_ranks: list[int] = field(default_factory=list)
    aggregated_metrics: dict[str, float] = field(default_factory=dict)
    new_lr: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "world_size": self.world_size,
            "commit": self.commit,
            "should_rollback": self.should_rollback,
            "should_save_anchor": self.should_save_anchor,
            "safe_anchor_path": self.safe_anchor_path,
            "safe_anchor_step": self.safe_anchor_step,
            "reason": self.reason,
            "triggers": list(self.triggers),
            "any_rank_non_finite": self.any_rank_non_finite,
            "failing_ranks": list(self.failing_ranks),
            "aggregated_metrics": dict(self.aggregated_metrics),
            "new_lr": self.new_lr,
        }


def aggregate_rank_metrics(
    per_rank_metrics: Iterable[Mapping[str, Any]],
    *,
    max_metrics: frozenset[str] = DEFAULT_RISK_MAX_METRICS,
) -> tuple[dict[str, float], bool, list[int]]:
    """Aggregate scalar metrics across ranks with risk-preserving semantics.

    - Any non-finite value on any rank marks ``any_non_finite=True`` and records
      that rank in ``failing_ranks`` while preserving ``float('nan')`` on the
      offending metric key so ``PreCommitGate`` reliably rejects the step.
    - Risk metrics in ``max_metrics`` are reduced via ``max`` (worst rank wins).
    - All other finite metrics are reduced via arithmetic ``mean``.
    """
    rank_list = list(per_rank_metrics)
    if not rank_list:
        return {}, False, []

    buckets: dict[str, list[float]] = {}
    non_finite_keys: set[str] = set()
    failing_ranks: list[int] = []

    for r_idx, metrics in enumerate(rank_list):
        rank_bad = False
        for key, raw in metrics.items():
            val = metric_float(raw)
            if val is None:
                continue
            if not isfinite(val):
                non_finite_keys.add(str(key))
                rank_bad = True
            else:
                buckets.setdefault(str(key), []).append(val)
        if rank_bad:
            failing_ranks.append(r_idx)

    aggregated: dict[str, float] = {}
    for key, vals in buckets.items():
        if key in non_finite_keys:
            aggregated[key] = float("nan")
        elif key in max_metrics:
            aggregated[key] = max(vals)
        else:
            aggregated[key] = sum(vals) / len(vals)
    for key in non_finite_keys:
        aggregated.setdefault(key, float("nan"))

    return aggregated, bool(failing_ranks), failing_ranks


class DistributedPreCommitBarrier:
    """Rank-0 authoritative Pre-Commit Gate with all-rank metric gather & decision broadcast."""

    def __init__(
        self,
        gate: PreCommitGate,
        *,
        backend: CollectiveBackend | None = None,
        risk_max_metrics: Iterable[str] | None = None,
    ) -> None:
        self.gate = gate
        self.backend: CollectiveBackend = backend or SingleProcessBackend()
        self.risk_max_metrics: frozenset[str] = (
            frozenset(risk_max_metrics) if risk_max_metrics is not None else DEFAULT_RISK_MAX_METRICS
        )
        self._decisions_count: int = 0
        self._rejected_count: int = 0

    @property
    def rank(self) -> int:
        return self.backend.rank

    @property
    def world_size(self) -> int:
        return self.backend.world_size

    def evaluate_synchronized(
        self,
        *,
        step: int,
        local_metrics: Mapping[str, Any],
        proposed_new_lr: float | None = None,
    ) -> DistributedPreCommitDecision:
        """Gather local metrics across ranks, evaluate on Rank 0, broadcast identical decision."""
        # Extract on the originating rank. Never pickle device tensors or autograd graphs.
        gathered = self.backend.all_gather_objects(scalar_metrics(local_metrics))

        decision: DistributedPreCommitDecision | None = None
        if self.rank == 0:
            agg, any_non_finite, failing_ranks = aggregate_rank_metrics(
                gathered,
                max_metrics=self.risk_max_metrics,
            )
            gate_dec: PreCommitDecision = self.gate.evaluate(step=step, metrics=agg)
            decision = DistributedPreCommitDecision(
                step=int(step),
                world_size=self.world_size,
                commit=gate_dec.commit,
                should_rollback=gate_dec.should_rollback,
                should_save_anchor=gate_dec.should_save_anchor,
                safe_anchor_path=gate_dec.safe_anchor_path,
                safe_anchor_step=gate_dec.safe_anchor_step,
                reason=gate_dec.reason,
                triggers=list(gate_dec.triggers),
                any_rank_non_finite=any_non_finite,
                failing_ranks=failing_ranks,
                aggregated_metrics=agg,
                new_lr=proposed_new_lr,
            )

        synced: DistributedPreCommitDecision = self.backend.broadcast_object(decision, src=0)
        self._decisions_count += 1
        if not synced.commit:
            self._rejected_count += 1
        return synced

    @staticmethod
    def evaluate_group_offline(
        gate: PreCommitGate,
        *,
        step: int,
        per_rank_metrics: list[Mapping[str, Any]],
        proposed_new_lr: float | None = None,
        risk_max_metrics: Iterable[str] | None = None,
    ) -> list[DistributedPreCommitDecision]:
        """Simulate a synchronized multi-rank barrier across ``N`` ranks in-process."""
        world_size = len(per_rank_metrics)
        group = InMemoryCollectiveGroup(world_size)
        barriers = [
            DistributedPreCommitBarrier(
                gate,
                backend=group.rank_backend(r),
                risk_max_metrics=risk_max_metrics,
            )
            for r in range(world_size)
        ]
        # Stage all ranks' local payloads before rank-0 gather + broadcast.
        payloads = [scalar_metrics(metrics) for metrics in per_rank_metrics]
        for r, payload in enumerate(payloads):
            backend = barriers[r].backend
            assert isinstance(backend, _InMemoryRankBackend)
            backend.stage_local_object(payload)

        results: list[DistributedPreCommitDecision] = []
        for r in range(world_size):
            results.append(
                barriers[r].evaluate_synchronized(
                    step=step,
                    local_metrics=payloads[r],
                    proposed_new_lr=proposed_new_lr if r == 0 else None,
                )
            )
        return results

    def fast_flag_consensus(self, local_veto: bool) -> bool:
        """Synchronize a single boolean veto flag across all ranks without full object gather.

        Uses ``backend.all_reduce_veto_flag`` when available (e.g.
        :class:`TorchDistributedBackend`), otherwise falls back to
        ``all_gather_objects`` so all collective backends remain compatible.
        """
        fast_fn = getattr(self.backend, "all_reduce_veto_flag", None)
        if callable(fast_fn):
            any_veto = bool(fast_fn(bool(local_veto)))
        else:
            flags = self.backend.all_gather_objects(1 if local_veto else 0)
            any_veto = any(bool(f) for f in flags)
        self._decisions_count += 1
        if any_veto:
            self._rejected_count += 1
        return any_veto

    def summary(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "world_size": self.world_size,
            "decisions_count": self._decisions_count,
            "rejected_count": self._rejected_count,
        }


__all__ = [
    "CollectiveBackend",
    "DEFAULT_RISK_MAX_METRICS",
    "DistributedPreCommitBarrier",
    "DistributedPreCommitDecision",
    "InMemoryCollectiveGroup",
    "SingleProcessBackend",
    "TorchDistributedBackend",
    "aggregate_rank_metrics",
]
