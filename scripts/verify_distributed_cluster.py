#!/usr/bin/env python3
"""Cluster-ready distributed control-plane verification harness for WeTrain.

Verifies governed LR broadcast, cooperative stop, and fail-closed cross-rank
fault propagation using ``ForeignTrainerAdapter`` across spawned ranks.

Honesty contract:
- On CPU-only hosts, runs multi-rank Gloo checks and explicitly marks NCCL,
  multi-GPU FSDP, and DeepSpeed Stage 2/3 checks as ``skipped`` with reasons.
- Never reports a Gloo fallback run as NCCL evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import tempfile
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class CheckOutcome:
    name: str
    status: str  # "passed" | "failed" | "skipped"
    backend: str
    world_size: int
    detail: str = ""
    evidence: dict[str, Any] | None = None


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _worker_governed_lr_and_stop(
    rank: int,
    world_size: int,
    backend: str,
    port: int,
    artifact_root: str,
    result_queue: Any,
) -> None:
    import torch
    import torch.distributed as dist

    from wetrain import AgentDecision, BaseAgent, Experiment, InterventionPolicy

    class _Step2HalveStep4StopAgent(BaseAgent):
        name = "dist-verify-agent"

        def observe(self, state: Any) -> None:
            self._step = state.step
            self._lr = state.learning_rate

        def decide(self, graph: Any, state: Any) -> AgentDecision | None:
            if state.step == 2 and state.learning_rate is not None:
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason="halve LR at step 2",
                    payload={"learning_rate": float(state.learning_rate) * 0.5},
                )
            if state.step == 4:
                return AgentDecision(action="stop_training", reason="cooperative stop at step 4")
            return None

        def apply(self, graph: Any, mutations: Any, decision: AgentDecision) -> None:
            if decision.action == "adjust_learning_rate":
                mutations.set_learning_rate(decision.payload["learning_rate"])
            elif decision.action == "stop_training":
                mutations.request_stop(decision.reason)

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    try:
        device = torch.device(f"cuda:{rank}") if backend == "nccl" else torch.device("cpu")
        torch.manual_seed(42)
        model = torch.nn.Linear(4, 1).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

        adapter = (
            Experiment("dist-cluster-verify", artifact_dir=Path(artifact_root), enable_checkpoints=False)
            .model("linear", in_features=4, out_features=1)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=6)
            .interventions(InterventionPolicy.learning_rate(max_calls=2, min_lr=1e-4, max_lr=1.0))
            .agent(_Step2HalveStep4StopAgent())
            .foreign_adapter(
                optimizer=optimizer,
                distributed_metric_reducer=lambda rows: {
                    "loss": sum(float(r["loss"]) for r in rows) / len(rows)
                },
                distributed_metric_reducer_id="mean-loss",
            )
        )

        consumed_lrs: list[float] = []
        stop_step: int | None = None
        for step in range(1, 7):
            consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
            x = torch.full((2, 4), float(rank + 1) * 0.1 * step, device=device)
            y = torch.ones((2, 1), device=device)
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            optimizer.step()
            res = adapter.report_step({"loss": float(loss.detach().cpu().item())}, step=step)
            if res.should_stop:
                stop_step = step
                break
        adapter.finish()
        result_queue.put(
            {
                "rank": rank,
                "consumed_lrs": consumed_lrs,
                "stop_step": stop_step,
                "intervention_counts": dict(adapter.bridge.intervention_tracker.counts),
                "ok": True,
            }
        )
    except Exception as exc:  # noqa: BLE001
        result_queue.put({"rank": rank, "ok": False, "error": repr(exc), "trace": traceback.format_exc()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _worker_fault_propagation(
    rank: int,
    world_size: int,
    backend: str,
    port: int,
    artifact_root: str,
    result_queue: Any,
) -> None:
    import torch
    import torch.distributed as dist

    from wetrain import Experiment

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    try:
        device = torch.device(f"cuda:{rank}") if backend == "nccl" else torch.device("cpu")
        model = torch.nn.Linear(2, 1).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        adapter = (
            Experiment("dist-fault-verify", artifact_dir=Path(artifact_root), enable_checkpoints=False)
            .model("linear", in_features=2, out_features=1)
            .optimizer("sgd", learning_rate=0.1)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=4)
            .foreign_adapter(optimizer=optimizer)
        )
        caught = None
        try:
            with adapter.native_training_session():
                adapter.report_step({"loss": 1.0}, step=1)
                if rank == 1:
                    raise RuntimeError("injected rank-1 native training failure")
        except RuntimeError as exc:
            caught = str(exc)
        result_queue.put(
            {
                "rank": rank,
                "caught": caught,
                "status": adapter.bridge.state.status,
                "recovery_required": bool(adapter.bridge.state.diagnostics.get("mutation_recovery_required")),
                "ok": caught is not None and adapter.bridge.state.status == "failed",
            }
        )
    except Exception as exc:  # noqa: BLE001
        result_queue.put({"rank": rank, "ok": False, "error": repr(exc)})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_spawn_check(name: str, worker_fn: Any, *, backend: str, world_size: int) -> CheckOutcome:
    import torch.multiprocessing as mp

    port = _find_free_port()
    ctx = mp.get_context("spawn")
    q: Any = ctx.Queue()
    with tempfile.TemporaryDirectory(prefix=f"wetrain-{name}-") as tmp:
        try:
            mp.spawn(worker_fn, args=(world_size, backend, port, tmp, q), nprocs=world_size, join=True)
        except Exception as exc:  # noqa: BLE001
            return CheckOutcome(name=name, status="failed", backend=backend, world_size=world_size, detail=repr(exc))
    rows = [q.get() for _ in range(world_size)]
    rows.sort(key=lambda r: r.get("rank", -1))
    if not all(r.get("ok") for r in rows):
        return CheckOutcome(
            name=name,
            status="failed",
            backend=backend,
            world_size=world_size,
            detail="One or more ranks failed",
            evidence={"ranks": rows},
        )
    if name.startswith("governed_lr_and_stop"):
        lrs0 = rows[0]["consumed_lrs"]
        stops = {r["stop_step"] for r in rows}
        if any(r["consumed_lrs"] != lrs0 for r in rows[1:]) or stops != {4} or lrs0 != [0.1, 0.1, 0.05, 0.05]:
            return CheckOutcome(
                name=name,
                status="failed",
                backend=backend,
                world_size=world_size,
                detail=f"Rank divergence: lrs={[r['consumed_lrs'] for r in rows]}, stops={stops}",
                evidence={"ranks": rows},
            )
    return CheckOutcome(
        name=name,
        status="passed",
        backend=backend,
        world_size=world_size,
        detail="All ranks agreed on governed control, stop, or fail-closed error state",
        evidence={"ranks": rows},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify WeTrain distributed control-plane contracts.")
    parser.add_argument("--backend", choices=["auto", "gloo", "nccl"], default="auto")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report.")
    args = parser.parse_args(argv)

    try:
        import torch
        import torch.distributed as dist
    except ImportError as exc:
        print(f"PyTorch is required to run distributed verification: {exc}", file=sys.stderr)
        return 1

    cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    nccl_available = bool(cuda_count >= args.world_size and dist.is_nccl_available())
    selected_backend = (
        ("nccl" if nccl_available else "gloo") if args.backend == "auto" else args.backend
    )

    outcomes: list[CheckOutcome] = []
    if selected_backend == "nccl" and not nccl_available:
        outcomes.append(
            CheckOutcome(
                name="governed_lr_and_stop_nccl",
                status="skipped",
                backend="nccl",
                world_size=args.world_size,
                detail=f"NCCL requires >= {args.world_size} CUDA GPUs (detected {cuda_count})",
            )
        )
    else:
        outcomes.append(
            _run_spawn_check(
                f"governed_lr_and_stop_{selected_backend}",
                _worker_governed_lr_and_stop,
                backend=selected_backend,
                world_size=args.world_size,
            )
        )
        outcomes.append(
            _run_spawn_check(
                f"fault_propagation_{selected_backend}",
                _worker_fault_propagation,
                backend=selected_backend,
                world_size=args.world_size,
            )
        )

    if selected_backend != "nccl":
        outcomes.append(
            CheckOutcome(
                name="nccl_multi_gpu_control_and_recovery",
                status="skipped",
                backend="nccl",
                world_size=args.world_size,
                detail=f"Host has {cuda_count} CUDA GPUs; Gloo run does not establish NCCL evidence",
            )
        )

    try:
        import deepspeed  # noqa: F401

        ds_installed = True
    except ImportError:
        ds_installed = False

    if not ds_installed or cuda_count < args.world_size:
        outcomes.append(
            CheckOutcome(
                name="deepspeed_zero_stage2_3_cluster",
                status="skipped",
                backend="deepspeed",
                world_size=args.world_size,
                detail=(
                    f"Requires deepspeed installed ({ds_installed}) and >= {args.world_size} CUDA GPUs "
                    f"(detected {cuda_count})"
                ),
            )
        )

    report = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_device_count": cuda_count,
            "nccl_available": nccl_available,
            "deepspeed_installed": ds_installed,
            "selected_backend": selected_backend,
        },
        "summary": {
            "passed": sum(1 for o in outcomes if o.status == "passed"),
            "failed": sum(1 for o in outcomes if o.status == "failed"),
            "skipped": sum(1 for o in outcomes if o.status == "skipped"),
        },
        "checks": [asdict(o) for o in outcomes],
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f"WeTrain Distributed Verification (backend={selected_backend}, cuda_gpus={cuda_count})")
        for o in outcomes:
            print(f"  [{o.status.upper():7s}] {o.name} (world_size={o.world_size}): {o.detail}")
        print(
            f"Summary: {report['summary']['passed']} passed, "
            f"{report['summary']['failed']} failed, {report['summary']['skipped']} skipped"
        )
    return 1 if report["summary"]["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
