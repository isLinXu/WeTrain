"""NCCL multi-GPU smoke tests (skipped without >=2 CUDA devices)."""

from __future__ import annotations

import os
from multiprocessing import get_context

import pytest
import torch

pytestmark = [pytest.mark.integration, pytest.mark.torch, pytest.mark.gpu]


def _nccl_ready() -> bool:
    return bool(
        torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
        and torch.distributed.is_available()
        and torch.distributed.is_nccl_available()
    )


def _nccl_worker(rank: int, world_size: int, master_port: int, queue: object) -> None:
    try:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(rank)
        torch.cuda.set_device(rank)
        torch.distributed.init_process_group(
            backend="nccl",
            init_method="env://",
            rank=rank,
            world_size=world_size,
        )
        tensor = torch.ones(1, device=f"cuda:{rank}") * float(rank + 1)
        torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)
        queue.put((rank, float(tensor.item())))  # type: ignore[attr-defined]
        torch.distributed.destroy_process_group()
    except Exception as exc:  # noqa: BLE001
        queue.put((rank, repr(exc)))  # type: ignore[attr-defined]


@pytest.mark.skipif(not _nccl_ready(), reason="requires >=2 CUDA GPUs with NCCL")
def test_nccl_two_gpu_allreduce_smoke() -> None:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        master_port = int(sock.getsockname()[1])

    ctx = get_context("spawn")
    queue = ctx.Queue()
    world_size = 2
    processes = [
        ctx.Process(target=_nccl_worker, args=(rank, world_size, master_port, queue))
        for rank in range(world_size)
    ]
    for process in processes:
        process.start()
    results: dict[int, object] = {}
    for _ in range(world_size):
        rank, value = queue.get(timeout=60)
        results[int(rank)] = value
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0

    # ranks contribute 1 and 2 → sum 3 on every rank
    assert results[0] == pytest.approx(3.0)
    assert results[1] == pytest.approx(3.0)
