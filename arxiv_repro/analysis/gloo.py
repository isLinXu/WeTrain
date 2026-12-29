"""CPU decision-path ablation. No model, gradient computation or optimizer."""

import itertools
import json
import math
import platform
import tempfile
from datetime import timedelta
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from wetrain.governance.distributed_pre_commit import DistributedPreCommitBarrier, TorchDistributedBackend
from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy


def worker(rank, init):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    gate = DistributedPreCommitBarrier(
        PreCommitGate(PreCommitGatePolicy(max_grad_norm=4.0)), backend=TorchDistributedBackend()
    )
    values = [0.0, 3.999, 4.0, 4.001, math.inf, math.nan]
    pairs = list(itertools.product(values, repeat=2))
    elapsed = {"flag": [], "gate": []}
    veto = 0

    def flag(x):
        bad = torch.tensor(int(not math.isfinite(x) or x > 4), dtype=torch.int32)
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
        return bool(bad.item())

    for i in range(1080):
        pair = pairs[i % 36]
        x = pair[rank]
        expect = any(not math.isfinite(v) or v > 4 for v in pair)
        order = ["flag", "gate"] if (i // 36) % 2 == 0 else ["gate", "flag"]
        for name in order:
            dist.barrier()
            start = perf_counter_ns()
            if name == "flag":
                rejected = flag(x)
            else:
                result = gate.evaluate_synchronized(step=i + 1, local_metrics={"grad_norm": x})
                rejected = not result.commit
            ns = perf_counter_ns() - start
            assert rejected == expect
            if i >= 72:
                elapsed[name].append(ns / 1000)
        assert list(result.failing_ranks) == [k for k, v in enumerate(pair) if not math.isfinite(v)]
        veto += int(expect and i >= 72)
    gathered = [None, None]
    dist.all_gather_object(gathered, elapsed)
    if rank == 0:
        out = dict(
            torch=torch.__version__,
            platform=platform.system(),
            arch=platform.machine(),
            warmup=72,
            steps=1008,
            vetoes=veto,
        )
        for name in elapsed:
            slowest = np.max([d[name] for d in gathered], axis=0)
            out[name] = dict(
                median_us=float(np.median(slowest)),
                p95_us=float(np.percentile(slowest, 95)),
                samples_us=slowest.tolist(),
            )
            print(name, out[name]["median_us"], out[name]["p95_us"], veto)
        Path("gloo.json").write_text(json.dumps(out, indent=2) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker, args=((Path(tmp) / "init").as_uri(),), nprocs=2)
