#!/usr/bin/env python3
"""Scaling microbenchmark for WeTrain's ``DistributedPreCommitBarrier``.

Measures per-step ``all_gather_object`` + Rank-0 ``PreCommitGate.evaluate`` +
``broadcast_object_list`` latency (mean / p50 / p95 / p99 ms) across arbitrary
``world_size`` values using either ``gloo`` (CPU/loopback) or ``nccl`` (multi-GPU,
<10 MB VRAM per rank).

Launch with::

    PYTHONPATH=src torchrun --nproc_per_node=8 scripts/benchmark_barrier_scaling.py \
        --backend nccl --iters 500 --warmup 50 --out results/barrier_ws8.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

from wetrain.governance.distributed_pre_commit import (
    DistributedPreCommitBarrier,
    TorchDistributedBackend,
)
from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
    return vals[idx]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["gloo", "nccl"], default="gloo")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    import torch.distributed as dist

    if args.backend == "nccl":
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", device_id=torch.device(f"cuda:{local_rank}"))
    else:
        dist.init_process_group(backend="gloo")

    rank = dist.get_rank()
    world = dist.get_world_size()
    barrier = DistributedPreCommitBarrier(
        PreCommitGate(PreCommitGatePolicy(max_grad_norm=4.0, max_kl=0.15, max_loss_ratio=2.8)),
        backend=TorchDistributedBackend(),
    )

    samples_ms: list[float] = []
    for i in range(args.warmup + args.iters):
        metrics = {
            "loss": 1.0 + 0.01 * (rank % 3),
            "grad_norm": 1.2 + 0.05 * rank,
            "dpo/kl_penalty": 0.02,
        }
        dist.barrier()
        t0 = time.perf_counter()
        dec = barrier.evaluate_synchronized(step=i + 1, local_metrics=metrics)
        dt_ms = (time.perf_counter() - t0) * 1e3
        assert dec.commit is True
        if i >= args.warmup:
            samples_ms.append(dt_ms)

    # Gather worst-rank latency per iteration via all_gather_object summary.
    s_sorted = sorted(samples_ms)
    local_stat = {
        "rank": rank,
        "mean_ms": statistics.mean(samples_ms),
        "p50_ms": _pct(s_sorted, 0.50),
        "p95_ms": _pct(s_sorted, 0.95),
        "p99_ms": _pct(s_sorted, 0.99),
        "max_ms": s_sorted[-1],
    }
    all_stats: list[dict | None] = [None] * world
    dist.all_gather_object(all_stats, local_stat)

    if rank == 0:
        valid = [x for x in all_stats if x is not None]
        summary = {
            "backend": args.backend,
            "world_size": world,
            "iters": args.iters,
            "warmup": args.warmup,
            "mean_ms": statistics.mean(x["mean_ms"] for x in valid),
            "p50_ms": max(x["p50_ms"] for x in valid),
            "p95_ms": max(x["p95_ms"] for x in valid),
            "p99_ms": max(x["p99_ms"] for x in valid),
            "max_ms": max(x["max_ms"] for x in valid),
            "per_rank": valid,
        }
        print("BARRIER_SCALING", json.dumps({k: v for k, v in summary.items() if k != "per_rank"}), flush=True)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2))

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
