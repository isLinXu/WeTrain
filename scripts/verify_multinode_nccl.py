#!/usr/bin/env python3
"""Multi-node multi-GPU NCCL verification for WeTrain (launched via torchrun).

Verifies across physical nodes:
1. ``fsdp-uninterrupted`` / ``fsdp-save`` / ``fsdp-resume``:
   134.4M-parameter 12-layer Transformer with FSDP (FULL_SHARD) + BF16 +
   PyTorch 2.x DCP sharded checkpoint on shared storage + WeTrain sidecar
   (``restore_checkpoint`` + ``restore_native_controls``).
2. ``fault-propagation``:
   Injects a native training failure on the highest rank (non-master node)
   inside ``adapter.native_training_session()`` and verifies all ranks across
   all nodes fail closed with ``mutation_recovery_required=True``.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path
from typing import Any


def _build_gpt125m() -> Any:
    import torch
    from torch import nn

    vocab_size, d_model, nhead, num_layers = 32000, 768, 12, 12

    class _GPT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(256, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 4,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
            self.norm = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
            return self.head(self.norm(self.encoder(self.tok_emb(x) + self.pos_emb(pos))))

    return _GPT()


def _make_batch(step: int, rank: int, *, batch_size: int = 8, seq_len: int = 128, vocab_size: int = 32000) -> Any:
    import torch

    gen = torch.Generator().manual_seed(1000 * step + rank)
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len + 1), generator=gen)
    return tokens[:, :-1], tokens[:, 1:]


def _make_agent() -> Any:
    from wetrain import AgentDecision, BaseAgent

    class _Step2And4Decay(BaseAgent):
        name = "multinode-lr-decay"

        def observe(self, state: Any) -> None:
            self._step = state.step
            self._lr = state.learning_rate

        def decide(self, graph: Any, state: Any) -> AgentDecision | None:
            if state.step in {2, 4} and state.learning_rate is not None:
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason=f"multi-node governed decay at step {state.step}",
                    payload={"learning_rate": float(state.learning_rate) * 0.5},
                )
            return None

        def apply(self, graph: Any, mutations: Any, decision: AgentDecision) -> None:
            mutations.set_learning_rate(decision.payload["learning_rate"])

    return _Step2And4Decay()


def _run_fsdp_phase(mode: str, shared_dir: Path, total_steps: int, ckpt_step: int) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict, set_state_dict
    from torch.distributed.checkpoint.stateful import Stateful
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp import ShardingStrategy

    from wetrain import Experiment, InterventionPolicy

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")

    class _AppState(Stateful):
        def __init__(self, model: Any, optim: Any) -> None:
            self.model = model
            self.optim = optim

        def state_dict(self) -> dict[str, Any]:
            m_sd, o_sd = get_state_dict(self.model, self.optim, options=StateDictOptions(full_state_dict=False))
            return {"model": m_sd, "optim": o_sd}

        def load_state_dict(self, state_dict: dict[str, Any]) -> None:
            set_state_dict(
                self.model,
                self.optim,
                model_state_dict=state_dict["model"],
                optim_state_dict=state_dict["optim"],
                options=StateDictOptions(full_state_dict=False),
            )

    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)

    base = _build_gpt125m()
    param_count = sum(p.numel() for p in base.parameters())
    model = FSDP(base.to(device), sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=local_rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    art_dir = shared_dir / ("fsdp_uninterrupted_art" if mode == "fsdp-uninterrupted" else "fsdp_joint_art")
    dcp_dir = shared_dir / f"fsdp_dcp_step{ckpt_step}"

    adapter = (
        Experiment("multinode-a100-fsdp", artifact_dir=art_dir, enable_checkpoints=True)
        .model("gpt125m_fsdp", params=param_count)
        .optimizer("adamw", learning_rate=1e-3)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=total_steps)
        .interventions(InterventionPolicy.learning_rate(max_calls=4, min_lr=1e-6, max_lr=1e-2))
        .agent(_make_agent())
        .foreign_adapter(
            optimizer=optimizer,
            distributed_metric_reducer=lambda rows: {
                "loss": sum(float(r["loss"]) for r in rows) / len(rows)
            },
            distributed_metric_reducer_id="mean-loss",
        )
    )

    start_step = 1
    if mode == "fsdp-resume":
        dcp.load({"app": _AppState(model, optimizer)}, checkpoint_id=str(dcp_dir))
        adapter.restore_checkpoint(step=ckpt_step)
        adapter.restore_native_controls()
        start_step = ckpt_step + 1

    end_step = ckpt_step if mode == "fsdp-save" else total_steps
    consumed_lrs: list[float] = []
    losses: list[float] = []

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    for step in range(start_step, end_step + 1):
        consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
        x, y = _make_batch(step, rank)
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
        loss.backward()
        model.clip_grad_norm_(1.0)
        optimizer.step()
        loss_val = float(loss.detach().cpu().item())
        losses.append(loss_val)

        if mode == "fsdp-save" and step == ckpt_step:
            dcp.save({"app": _AppState(model, optimizer)}, checkpoint_id=str(dcp_dir))
            dist.barrier()
            adapter.report_step({"loss": loss_val}, step=step, save_checkpoint=False)
            adapter.publish_checkpoint(step=ckpt_step, required=True)
        else:
            adapter.report_step({"loss": loss_val}, step=step, save_checkpoint=False)

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    adapter.finish()

    vec_path = None
    if mode in {"fsdp-uninterrupted", "fsdp-resume"}:
        final_sd, _ = get_state_dict(
            model, optimizer, options=StateDictOptions(full_state_dict=True, cpu_offload=True)
        )
        if rank == 0:
            flat = torch.cat([t.detach().float().cpu().reshape(-1) for t in final_sd.values()])
            out_path = shared_dir / f"{mode}_rank0.pt"
            torch.save(flat, out_path)
            vec_path = str(out_path)

    record = {
        "mode": mode,
        "hostname": socket.gethostname(),
        "rank": rank,
        "local_rank": local_rank,
        "world_size": world_size,
        "param_count": param_count,
        "consumed_lrs": consumed_lrs,
        "losses": losses,
        "interventions": dict(adapter.bridge.intervention_tracker.counts),
        "elapsed_seconds": round(elapsed, 3),
        "tokens_per_sec": round((len(consumed_lrs) * 8 * 128 * world_size) / max(1e-6, elapsed), 1),
        "peak_vram_gb": round(peak_vram_gb, 3),
        "vec_path": vec_path,
    }
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, record)
    return {"ranks": gathered}


def _run_fault_propagation(shared_dir: Path) -> dict[str, Any]:
    import torch
    import torch.distributed as dist

    from wetrain import Experiment

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")

    model = torch.nn.Linear(4, 1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    adapter = (
        Experiment("multinode-fault-test", artifact_dir=shared_dir / "fault_art", enable_checkpoints=False)
        .model("linear", in_features=4, out_features=1)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=4)
        .foreign_adapter(optimizer=optimizer)
    )
    caught = None
    try:
        with adapter.native_training_session():
            adapter.report_step({"loss": 1.0}, step=1)
            if rank == world_size - 1:
                raise RuntimeError(f"injected remote node failure on rank {rank} ({socket.gethostname()})")
    except RuntimeError as exc:
        caught = str(exc)

    record = {
        "hostname": socket.gethostname(),
        "rank": rank,
        "world_size": world_size,
        "caught": caught,
        "status": adapter.bridge.state.status,
        "recovery_required": bool(adapter.bridge.state.diagnostics.get("mutation_recovery_required")),
        "ok": caught is not None and adapter.bridge.state.status == "failed",
    }
    gathered: list[Any] = [None] * world_size
    dist.all_gather_object(gathered, record)
    return {"ranks": gathered}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Multi-node NCCL verification for WeTrain.")
    parser.add_argument(
        "--mode",
        choices=["fsdp-uninterrupted", "fsdp-save", "fsdp-resume", "fault-propagation", "compare"],
        required=True,
    )
    parser.add_argument("--shared-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--checkpoint-step", type=int, default=2)
    args = parser.parse_args(argv)

    if args.mode == "compare":
        import torch

        full = json.loads((args.shared_dir / "fsdp-uninterrupted.json").read_text())["ranks"]
        part1 = json.loads((args.shared_dir / "fsdp-save.json").read_text())["ranks"]
        part2 = json.loads((args.shared_dir / "fsdp-resume.json").read_text())["ranks"]
        fault = json.loads((args.shared_dir / "fault-propagation.json").read_text())["ranks"]

        v_full = torch.load(full[0]["vec_path"], map_location="cpu", weights_only=True)
        v_res = torch.load(part2[0]["vec_path"], map_location="cpu", weights_only=True)
        max_diff = float((v_full - v_res).abs().max().item())

        combined_lrs = part1[0]["consumed_lrs"] + part2[0]["consumed_lrs"]
        lr_parity = combined_lrs == full[0]["consumed_lrs"] and all(
            r["consumed_lrs"] == part2[0]["consumed_lrs"] for r in part2[1:]
        )
        interv_parity = part2[0]["interventions"] == full[0]["interventions"] and all(
            r["interventions"] == part2[0]["interventions"] for r in part2[1:]
        )
        hosts = sorted({r["hostname"] for r in full})
        fault_ok = all(r["ok"] and r["recovery_required"] for r in fault)

        summary = {
            "hosts": hosts,
            "num_nodes": len(hosts),
            "world_size": full[0]["world_size"],
            "param_count": full[0]["param_count"],
            "fsdp_multinode_joint_recovery": {
                "status": "passed" if (lr_parity and interv_parity and max_diff <= 1e-3 and len(hosts) >= 2) else "failed",
                "lr_parity": lr_parity,
                "intervention_parity": interv_parity,
                "max_abs_param_diff_uninterrupted_vs_resumed": max_diff,
                "uninterrupted_lrs": full[0]["consumed_lrs"],
                "resumed_combined_lrs": combined_lrs,
                "uninterrupted_losses_step3_6": full[0]["losses"][args.checkpoint_step :],
                "resumed_losses_step3_6": part2[0]["losses"],
                "uninterrupted_tokens_per_sec": full[0]["tokens_per_sec"],
                "resumed_tokens_per_sec": part2[0]["tokens_per_sec"],
                "peak_vram_gb": max(r["peak_vram_gb"] for r in full),
            },
            "multinode_fault_propagation": {
                "status": "passed" if (fault_ok and len(hosts) >= 2) else "failed",
                "ranks": fault,
            },
        }
        print(json.dumps(summary, indent=2))
        ok = (
            summary["fsdp_multinode_joint_recovery"]["status"] == "passed"
            and summary["multinode_fault_propagation"]["status"] == "passed"
        )
        return 0 if ok else 1

    import torch
    import torch.distributed as dist

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl")
    try:
        args.shared_dir.mkdir(parents=True, exist_ok=True)
        if args.mode == "fault-propagation":
            payload = _run_fault_propagation(args.shared_dir)
        else:
            payload = _run_fsdp_phase(args.mode, args.shared_dir, args.steps, args.checkpoint_step)
        if dist.get_rank() == 0:
            (args.shared_dir / f"{args.mode}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
