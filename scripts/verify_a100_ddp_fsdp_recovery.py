#!/usr/bin/env python3
"""Real multi-GPU NCCL verification for PyTorch DDP & FSDP + joint checkpoint recovery.

Supports both a quick 11M-parameter smoke preset (``--scale small``) and a
GPT-2-Small-class ~125M-parameter preset (``--scale gpt125m``) with optional
BF16 autocast and full FSDP model + sharded optimizer state recovery:

1. ``ddp_nccl_joint_recovery``:
   - Compares an uninterrupted N-step DDP+NCCL run against a run interrupted at
     ``checkpoint_step``, restored from native model/optimizer checkpoint +
     WeTrain sidecar (``restore_checkpoint`` + ``restore_native_controls``),
     and resumed through ``steps``.
   - Verifies consumed LR parity, intervention counts, cross-rank weight identity,
     and uninterrupted-vs-resumed parameter parity, plus throughput and peak VRAM.
2. ``fsdp_nccl_joint_recovery``:
   - Wraps the Transformer in ``FullyShardedDataParallel`` (FULL_SHARD) across
     CUDA ranks under NCCL.
   - Compares an uninterrupted FSDP run against a run interrupted at
     ``checkpoint_step``, saving BOTH full model state and sharded optimizer state
     via ``torch.distributed.checkpoint.state_dict.{get_state_dict,set_state_dict}``
     alongside the WeTrain sidecar, then reloading and resuming through ``steps``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ScalePreset:
    vocab_size: int
    d_model: int
    nhead: int
    num_layers: int
    batch_size: int
    seq_len: int


PRESETS: dict[str, ScalePreset] = {
    "small": ScalePreset(vocab_size=512, d_model=384, nhead=6, num_layers=6, batch_size=8, seq_len=32),
    "gpt125m": ScalePreset(vocab_size=32000, d_model=768, nhead=12, num_layers=12, batch_size=8, seq_len=128),
}


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _build_transformer(preset: ScalePreset) -> Any:
    import torch
    from torch import nn

    class _GPTModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(preset.vocab_size, preset.d_model)
            self.pos_emb = nn.Embedding(max(256, preset.seq_len + 8), preset.d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=preset.d_model,
                nhead=preset.nhead,
                dim_feedforward=preset.d_model * 4,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=preset.num_layers)
            self.norm = nn.LayerNorm(preset.d_model)
            self.head = nn.Linear(preset.d_model, preset.vocab_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            pos = torch.arange(x.size(1), device=x.device).unsqueeze(0)
            h = self.tok_emb(x) + self.pos_emb(pos)
            h = self.encoder(h)
            return self.head(self.norm(h))

    return _GPTModel()


def _make_step_batch(step: int, rank: int, preset: ScalePreset) -> Any:
    import torch

    gen = torch.Generator().manual_seed(1000 * step + rank)
    tokens = torch.randint(0, preset.vocab_size, (preset.batch_size, preset.seq_len + 1), generator=gen)
    return tokens[:, :-1], tokens[:, 1:]


def _make_scheduled_lr_agent(decay_steps: tuple[int, ...]) -> Any:
    from wetrain import AgentDecision, BaseAgent

    decay_set = set(decay_steps)

    class _ScheduledDecayAgent(BaseAgent):
        name = "scheduled-lr-decay"

        def observe(self, state: Any) -> None:
            self._step = state.step
            self._lr = state.learning_rate

        def decide(self, graph: Any, state: Any) -> AgentDecision | None:
            if state.step in decay_set and state.learning_rate is not None:
                return AgentDecision(
                    action="adjust_learning_rate",
                    reason=f"scheduled governed decay at step {state.step}",
                    payload={"learning_rate": float(state.learning_rate) * 0.5},
                )
            return None

        def apply(self, graph: Any, mutations: Any, decision: AgentDecision) -> None:
            mutations.set_learning_rate(decision.payload["learning_rate"])

    return _ScheduledDecayAgent()


def _ddp_worker(
    rank: int,
    world_size: int,
    port: int,
    work_dir: str,
    mode: str,
    cfg: dict[str, Any],
    result_queue: Any,
) -> None:
    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel as DDP

    from wetrain import Experiment, InterventionPolicy

    preset = PRESETS[cfg["scale"]]
    total_steps: int = cfg["steps"]
    ckpt_step: int = cfg["checkpoint_step"]
    decay_steps: tuple[int, ...] = tuple(cfg["decay_steps"])
    use_bf16: bool = cfg["bf16"]

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        device = torch.device(f"cuda:{rank}")
        torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)

        base_model = _build_transformer(preset).to(device)
        param_count = sum(p.numel() for p in base_model.parameters())
        ddp_model = DDP(base_model, device_ids=[rank])
        optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-3, weight_decay=0.01)

        artifact_root = Path(work_dir) / ("ddp_uninterrupted" if mode == "uninterrupted" else "ddp_resumed_src")
        native_ckpt = Path(work_dir) / f"ddp_native_step{ckpt_step}.pt"

        adapter = (
            Experiment("a100-ddp-recovery", artifact_dir=artifact_root, enable_checkpoints=True)
            .model(cfg["scale"], params=param_count)
            .optimizer("adamw", learning_rate=1e-3)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=total_steps)
            .interventions(InterventionPolicy.learning_rate(max_calls=len(decay_steps) + 2, min_lr=1e-6, max_lr=1e-2))
            .agent(_make_scheduled_lr_agent(decay_steps))
            .foreign_adapter(
                optimizer=optimizer,
                distributed_metric_reducer=lambda rows: {
                    "loss": sum(float(r["loss"]) for r in rows) / len(rows)
                },
                distributed_metric_reducer_id="mean-loss",
            )
        )

        start_step = 1
        consumed_lrs: list[float] = []
        losses: list[float] = []

        if mode == "resume":
            state_ckpt = torch.load(native_ckpt, map_location=device, weights_only=True)
            ddp_model.module.load_state_dict(state_ckpt["model"])
            optimizer.load_state_dict(state_ckpt["optimizer"])
            adapter.restore_checkpoint(step=ckpt_step)
            adapter.restore_native_controls()
            start_step = ckpt_step + 1

        end_step = ckpt_step if mode == "save_only" else total_steps
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for step in range(start_step, end_step + 1):
            consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
            x, y = _make_step_batch(step, rank, preset)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = ddp_model(x)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
            optimizer.step()
            loss_val = float(loss.detach().cpu().item())
            losses.append(loss_val)

            if mode == "save_only" and step == ckpt_step:
                if rank == 0:
                    torch.save(
                        {"model": ddp_model.module.state_dict(), "optimizer": optimizer.state_dict()},
                        native_ckpt,
                    )
                dist.barrier()
                adapter.report_step({"loss": loss_val}, step=step, save_checkpoint=False)
                adapter.publish_checkpoint(step=ckpt_step, required=True)
            else:
                adapter.report_step({"loss": loss_val}, step=step, save_checkpoint=False)

        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        tokens_processed = len(consumed_lrs) * preset.batch_size * preset.seq_len * world_size
        adapter.finish()

        vec_path: str | None = None
        if mode in {"uninterrupted", "resume"}:
            # Save sample of parameters + full flat norm/checksum for fast exact comparison
            flat = torch.cat([p.detach().float().cpu().reshape(-1) for p in ddp_model.module.parameters()])
            out_vec_path = Path(work_dir) / f"ddp_{mode}_rank{rank}.pt"
            torch.save(flat, out_vec_path)
            vec_path = str(out_vec_path)

        result_queue.put(
            {
                "rank": rank,
                "mode": mode,
                "param_count": param_count,
                "consumed_lrs": consumed_lrs,
                "losses": losses,
                "interventions": dict(adapter.bridge.intervention_tracker.counts),
                "elapsed_seconds": round(elapsed, 3),
                "tokens_per_sec": round(tokens_processed / max(1e-6, elapsed), 1),
                "peak_vram_gb": round(peak_vram_gb, 3),
                "vec_path": vec_path,
                "ok": True,
            }
        )
    except Exception as exc:  # noqa: BLE001
        result_queue.put({"rank": rank, "mode": mode, "ok": False, "error": repr(exc), "trace": traceback.format_exc()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _fsdp_worker(
    rank: int,
    world_size: int,
    port: int,
    work_dir: str,
    mode: str,
    cfg: dict[str, Any],
    result_queue: Any,
) -> None:
    import torch
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_state_dict,
        set_state_dict,
    )
    from torch.distributed.checkpoint.stateful import Stateful
    from torch.distributed.fsdp import (
        FullyShardedDataParallel as FSDP,
    )
    from torch.distributed.fsdp import (
        ShardingStrategy,
    )

    from wetrain import Experiment, InterventionPolicy

    class _AppState(Stateful):
        def __init__(self, model: Any, optim: Any) -> None:
            self.model = model
            self.optim = optim

        def state_dict(self) -> dict[str, Any]:
            model_sd, optim_sd = get_state_dict(
                self.model, self.optim, options=StateDictOptions(full_state_dict=False)
            )
            return {"model": model_sd, "optim": optim_sd}

        def load_state_dict(self, state_dict: dict[str, Any]) -> None:
            set_state_dict(
                self.model,
                self.optim,
                model_state_dict=state_dict["model"],
                optim_state_dict=state_dict["optim"],
                options=StateDictOptions(full_state_dict=False),
            )

    preset = PRESETS[cfg["scale"]]
    total_steps: int = cfg["steps"]
    ckpt_step: int = cfg["checkpoint_step"]
    decay_steps: tuple[int, ...] = tuple(cfg["decay_steps"])
    use_bf16: bool = cfg["bf16"]

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        device = torch.device(f"cuda:{rank}")
        torch.cuda.reset_peak_memory_stats(device)
        torch.manual_seed(5678)
        torch.cuda.manual_seed_all(5678)

        base_model = _build_transformer(preset)
        param_count = sum(p.numel() for p in base_model.parameters())
        fsdp_model = FSDP(
            base_model.to(device),
            sharding_strategy=ShardingStrategy.FULL_SHARD,
            device_id=rank,
        )
        optimizer = torch.optim.AdamW(fsdp_model.parameters(), lr=1e-3, weight_decay=0.01)

        artifact_root = Path(work_dir) / ("fsdp_uninterrupted" if mode == "uninterrupted" else "fsdp_resumed_src")
        native_ckpt_dir = Path(work_dir) / f"fsdp_dcp_step{ckpt_step}"

        adapter = (
            Experiment("a100-fsdp-recovery", artifact_dir=artifact_root, enable_checkpoints=True)
            .model(f"{cfg['scale']}_fsdp", params=param_count)
            .optimizer("adamw", learning_rate=1e-3)
            .goal(primary_metric="loss", direction="min", target=0.0, max_steps=total_steps)
            .interventions(InterventionPolicy.learning_rate(max_calls=len(decay_steps) + 2, min_lr=1e-6, max_lr=1e-2))
            .agent(_make_scheduled_lr_agent(decay_steps))
            .foreign_adapter(
                optimizer=optimizer,
                distributed_metric_reducer=lambda rows: {
                    "loss": sum(float(r["loss"]) for r in rows) / len(rows)
                },
                distributed_metric_reducer_id="mean-loss",
            )
        )

        start_step = 1
        consumed_lrs: list[float] = []
        losses: list[float] = []

        if mode == "resume":
            app_state = _AppState(fsdp_model, optimizer)
            dcp.load({"app": app_state}, checkpoint_id=str(native_ckpt_dir))
            adapter.restore_checkpoint(step=ckpt_step)
            adapter.restore_native_controls()
            start_step = ckpt_step + 1

        end_step = ckpt_step if mode == "save_only" else total_steps
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for step in range(start_step, end_step + 1):
            consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
            x, y = _make_step_batch(step, rank, preset)
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = fsdp_model(x)
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            fsdp_model.clip_grad_norm_(1.0)
            optimizer.step()
            loss_val = float(loss.detach().cpu().item())
            losses.append(loss_val)

            if mode == "save_only" and step == ckpt_step:
                app_state = _AppState(fsdp_model, optimizer)
                dcp.save({"app": app_state}, checkpoint_id=str(native_ckpt_dir))
                dist.barrier()
                adapter.report_step({"loss": loss_val}, step=step, save_checkpoint=False)
                adapter.publish_checkpoint(step=ckpt_step, required=True)
            else:
                adapter.report_step({"loss": loss_val}, step=step, save_checkpoint=False)

        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - t0
        peak_vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        tokens_processed = len(consumed_lrs) * preset.batch_size * preset.seq_len * world_size
        adapter.finish()

        vec_path: str | None = None
        if mode in {"uninterrupted", "resume"}:
            gather_opts = StateDictOptions(full_state_dict=True, cpu_offload=True)
            final_model_sd, _ = get_state_dict(fsdp_model, optimizer, options=gather_opts)
            if rank == 0:
                flat = torch.cat([t.detach().float().cpu().reshape(-1) for t in final_model_sd.values()])
                out_vec_path = Path(work_dir) / f"fsdp_{mode}_rank0.pt"
                torch.save(flat, out_vec_path)
                vec_path = str(out_vec_path)

        result_queue.put(
            {
                "rank": rank,
                "mode": mode,
                "param_count": param_count,
                "consumed_lrs": consumed_lrs,
                "losses": losses,
                "interventions": dict(adapter.bridge.intervention_tracker.counts),
                "elapsed_seconds": round(elapsed, 3),
                "tokens_per_sec": round(tokens_processed / max(1e-6, elapsed), 1),
                "peak_vram_gb": round(peak_vram_gb, 3),
                "vec_path": vec_path,
                "ok": True,
            }
        )
    except Exception as exc:  # noqa: BLE001
        result_queue.put({"rank": rank, "mode": mode, "ok": False, "error": repr(exc), "trace": traceback.format_exc()})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _spawn(worker: Any, world_size: int, work_dir: str, mode: str, cfg: dict[str, Any]) -> list[dict[str, Any]]:
    import torch.multiprocessing as mp

    port = _find_free_port()
    ctx = mp.get_context("spawn")
    q: Any = ctx.Queue()
    mp.spawn(worker, args=(world_size, port, work_dir, mode, cfg, q), nprocs=world_size, join=True)
    rows = [q.get() for _ in range(world_size)]
    rows.sort(key=lambda r: r.get("rank", -1))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify real multi-GPU NCCL DDP & FSDP joint recovery.")
    parser.add_argument("--scale", choices=sorted(PRESETS), default="small")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--checkpoint-step", type=int, default=2)
    parser.add_argument("--bf16", action="store_true", help="Enable BF16 autocast.")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    import torch

    cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if cuda_count < args.world_size:
        print(f"Requires >= {args.world_size} CUDA GPUs, detected {cuda_count}", file=sys.stderr)
        return 1

    decay_steps = (args.checkpoint_step, min(args.steps - 1, args.checkpoint_step + 2))
    cfg = {
        "scale": args.scale,
        "steps": args.steps,
        "checkpoint_step": args.checkpoint_step,
        "decay_steps": decay_steps,
        "bf16": args.bf16,
    }
    gpu_name = torch.cuda.get_device_name(0)
    results: dict[str, Any] = {
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "gpu_name": gpu_name,
            "world_size": args.world_size,
            "scale": args.scale,
            "steps": args.steps,
            "checkpoint_step": args.checkpoint_step,
            "decay_steps": list(decay_steps),
            "bf16": args.bf16,
        },
        "checks": {},
    }

    with tempfile.TemporaryDirectory(prefix="wetrain-a100-ddp-fsdp-") as work_dir:
        # 1. DDP uninterrupted vs interrupted-and-resumed parity
        ddp_full = _spawn(_ddp_worker, args.world_size, work_dir, "uninterrupted", cfg)
        ddp_part1 = _spawn(_ddp_worker, args.world_size, work_dir, "save_only", cfg)
        ddp_part2 = _spawn(_ddp_worker, args.world_size, work_dir, "resume", cfg)

        ddp_ok = all(r.get("ok") for r in (*ddp_full, *ddp_part1, *ddp_part2))
        ddp_detail: dict[str, Any] = {
            "uninterrupted_rank0": ddp_full[0],
            "part1_rank0": ddp_part1[0],
            "part2_rank0": ddp_part2[0],
        }
        if not ddp_ok:
            ddp_detail["errors"] = [r for r in (*ddp_full, *ddp_part1, *ddp_part2) if not r.get("ok")]
        else:
            full_vecs = [torch.load(r["vec_path"], map_location="cpu", weights_only=True) for r in ddp_full]
            res_vecs = [torch.load(r["vec_path"], map_location="cpu", weights_only=True) for r in ddp_part2]
            max_diff_uninterrupted_vs_resumed = float((full_vecs[0] - res_vecs[0]).abs().max().item())
            max_diff_cross_rank_full = max(float((full_vecs[0] - v).abs().max().item()) for v in full_vecs[1:])
            max_diff_cross_rank_resumed = max(float((res_vecs[0] - v).abs().max().item()) for v in res_vecs[1:])

            combined_lrs = ddp_part1[0]["consumed_lrs"] + ddp_part2[0]["consumed_lrs"]
            lr_parity = combined_lrs == ddp_full[0]["consumed_lrs"] and all(
                r["consumed_lrs"] == ddp_part2[0]["consumed_lrs"] for r in ddp_part2[1:]
            )
            interv_parity = ddp_part2[0]["interventions"] == ddp_full[0]["interventions"] and all(
                r["interventions"] == ddp_part2[0]["interventions"] for r in ddp_part2[1:]
            )
            tol = 1e-3 if args.bf16 else 1e-4
            param_parity = (
                max_diff_uninterrupted_vs_resumed <= tol
                and max_diff_cross_rank_full == 0.0
                and max_diff_cross_rank_resumed == 0.0
            )
            ddp_ok = lr_parity and interv_parity and param_parity
            ddp_detail["metrics"] = {
                "param_count": ddp_full[0]["param_count"],
                "uninterrupted_lrs": ddp_full[0]["consumed_lrs"],
                "resumed_combined_lrs": combined_lrs,
                "lr_parity": lr_parity,
                "intervention_parity": interv_parity,
                "max_abs_param_diff_uninterrupted_vs_resumed": max_diff_uninterrupted_vs_resumed,
                "max_abs_param_diff_cross_rank_full": max_diff_cross_rank_full,
                "max_abs_param_diff_cross_rank_resumed": max_diff_cross_rank_resumed,
                "uninterrupted_tokens_per_sec": ddp_full[0]["tokens_per_sec"],
                "peak_vram_gb": max(r["peak_vram_gb"] for r in ddp_full),
            }
        results["checks"]["ddp_nccl_joint_recovery"] = {"status": "passed" if ddp_ok else "failed", **ddp_detail}

        # 2. FSDP FULL_SHARD uninterrupted vs interrupted-and-resumed (model + sharded optimizer + sidecar)
        fsdp_full = _spawn(_fsdp_worker, args.world_size, work_dir, "uninterrupted", cfg)
        fsdp_part1 = _spawn(_fsdp_worker, args.world_size, work_dir, "save_only", cfg)
        fsdp_part2 = _spawn(_fsdp_worker, args.world_size, work_dir, "resume", cfg)

        fsdp_ok = all(r.get("ok") for r in (*fsdp_full, *fsdp_part1, *fsdp_part2))
        fsdp_detail: dict[str, Any] = {
            "uninterrupted_rank0": fsdp_full[0],
            "part1_rank0": fsdp_part1[0],
            "part2_rank0": fsdp_part2[0],
        }
        if not fsdp_ok:
            fsdp_detail["errors"] = [r for r in (*fsdp_full, *fsdp_part1, *fsdp_part2) if not r.get("ok")]
        else:
            full_v = torch.load(fsdp_full[0]["vec_path"], map_location="cpu", weights_only=True)
            res_v = torch.load(fsdp_part2[0]["vec_path"], map_location="cpu", weights_only=True)
            max_diff_fsdp = float((full_v - res_v).abs().max().item())

            combined_fsdp_lrs = fsdp_part1[0]["consumed_lrs"] + fsdp_part2[0]["consumed_lrs"]
            lrs_match = combined_fsdp_lrs == fsdp_full[0]["consumed_lrs"] and all(
                r["consumed_lrs"] == fsdp_part2[0]["consumed_lrs"] for r in fsdp_part2[1:]
            )
            intervs_match = fsdp_part2[0]["interventions"] == fsdp_full[0]["interventions"] and all(
                r["interventions"] == fsdp_part2[0]["interventions"] for r in fsdp_part2[1:]
            )
            tol = 1e-3 if args.bf16 else 1e-4
            fsdp_ok = lrs_match and intervs_match and max_diff_fsdp <= tol
            fsdp_detail["metrics"] = {
                "param_count": fsdp_full[0]["param_count"],
                "uninterrupted_lrs": fsdp_full[0]["consumed_lrs"],
                "resumed_combined_lrs": combined_fsdp_lrs,
                "lr_parity": lrs_match,
                "intervention_parity": intervs_match,
                "max_abs_param_diff_uninterrupted_vs_resumed": max_diff_fsdp,
                "uninterrupted_tokens_per_sec": fsdp_full[0]["tokens_per_sec"],
                "peak_vram_gb": max(r["peak_vram_gb"] for r in fsdp_full),
            }
        results["checks"]["fsdp_nccl_joint_recovery"] = {"status": "passed" if fsdp_ok else "failed", **fsdp_detail}

    passed = sum(1 for c in results["checks"].values() if c["status"] == "passed")
    failed = sum(1 for c in results["checks"].values() if c["status"] == "failed")
    results["summary"] = {"passed": passed, "failed": failed}

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        print(
            f"A100 DDP & FSDP Joint Recovery ({args.world_size}x {gpu_name}, scale={args.scale}, "
            f"bf16={args.bf16}, steps={args.steps})"
        )
        for name, item in results["checks"].items():
            print(f"  [{item['status'].upper():6s}] {name}: {item.get('metrics', item)}")
    return 1 if failed > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
