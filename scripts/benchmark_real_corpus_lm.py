#!/usr/bin/env python3
"""Real-corpus Causal Transformer LM benchmark: Cosine & WSD vs WeTrain Control Plane.

Trains a byte-level Causal Transformer LM (~10.8M params) on real source code +
English docstrings from the Python standard library (strict file-level train/val
split, zero leakage) under identical initialization, batch order, and token
budget.

Compares four policies across multiple seeds:
- ``cosine``: linear warmup + cosine annealing to ``min_lr``
- ``wsd``: Warmup-Stable-Decay (warmup -> constant plateau -> 20% linear decay)
- ``wetrain_plateau``: ``PlateauLRDecayAgent`` under ``InterventionPolicy``
- ``wetrain_stage_machine``: ``StageMachineAgent`` under ``InterventionPolicy``

Supports two regimes:
- ``standard``: well-tuned initial LR (default ``1e-3``)
- ``aggressive_lr``: intentionally aggressive initial LR (default ``4e-3``) to
  test reactive governed control vs open-loop schedules under overshoot/instability

Usage:
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=src python scripts/benchmark_real_corpus_lm.py \
        --device cuda --bf16 --steps 300 --seeds 7,11,19 --regime both --json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunResult:
    regime: str
    policy: str
    seed: int
    base_lr: float
    best_val_loss: float
    final_val_loss: float
    best_val_bpb: float
    steps: int
    tokens_processed: int
    wall_seconds: float
    tokens_per_sec: float
    interventions: int
    consumed_lr_min: float
    consumed_lr_max: float
    diverged: bool


def _load_stdlib_corpus(
    *,
    corpus_dir: Path | None = None,
    max_bytes: int = 8_000_000,
    val_file_fraction: float = 0.15,
) -> tuple[bytes, bytes, dict[str, Any]]:
    root = corpus_dir if corpus_dir is not None else Path(os.__file__).resolve().parent
    py_files = sorted(
        p for p in root.glob("*.py") if p.is_file() and p.stat().st_size > 256
    )
    # Include one level of stdlib packages (excluding test/ to keep clean code+docs).
    for sub in sorted(root.iterdir()):
        if sub.is_dir() and sub.name not in {"test", "tests", "__pycache__", "site-packages"}:
            for p in sorted(sub.glob("*.py")):
                if p.is_file() and p.stat().st_size > 256:
                    py_files.append(p)

    n_val = max(1, int(len(py_files) * val_file_fraction))
    # Deterministic interleaved split by index modulo to balance file types across splits.
    val_stride = max(2, len(py_files) // n_val)
    train_buf = bytearray()
    val_buf = bytearray()
    train_files = 0
    val_files = 0
    for idx, path in enumerate(py_files):
        try:
            raw = path.read_bytes()
        except OSError:
            continue
        if idx % val_stride == 0:
            val_buf.extend(raw)
            val_buf.append(10)
            val_files += 1
        else:
            if len(train_buf) < max_bytes:
                train_buf.extend(raw)
                train_buf.append(10)
                train_files += 1

    meta = {
        "corpus_root": str(root),
        "train_files": train_files,
        "val_files": val_files,
        "train_bytes": len(train_buf),
        "val_bytes": len(val_buf),
    }
    return bytes(train_buf), bytes(val_buf), meta


def _cosine_lr(step: int, *, total_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (step / warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _wsd_lr(
    step: int,
    *,
    total_steps: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
    decay_fraction: float = 0.2,
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr * (step / warmup_steps)
    decay_steps = max(1, int(total_steps * decay_fraction))
    decay_start = max(warmup_steps + 1, total_steps - decay_steps)
    if step < decay_start:
        return base_lr
    progress = (step - decay_start) / max(1, total_steps - decay_start)
    progress = min(1.0, max(0.0, progress))
    return base_lr - progress * (base_lr - min_lr)


def _build_causal_lm(
    *,
    vocab_size: int = 256,
    d_model: int = 384,
    nhead: int = 6,
    num_layers: int = 6,
    dim_feedforward: int = 1536,
    max_seq_len: int = 256,
) -> Any:
    import torch
    from torch import nn

    class _CausalByteLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(vocab_size, d_model)
            self.pos_emb = nn.Embedding(max_seq_len, d_model)
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
            self.ln_f = nn.LayerNorm(d_model)
            self.head = nn.Linear(d_model, vocab_size, bias=False)
            self.head.weight = self.tok_emb.weight
            mask = torch.triu(torch.full((max_seq_len, max_seq_len), float("-inf")), diagonal=1)
            self.register_buffer("causal_mask", mask, persistent=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _, t = x.shape
            pos = torch.arange(t, device=x.device).unsqueeze(0)
            h = self.tok_emb(x) + self.pos_emb(pos)
            mask = self.causal_mask[:t, :t]
            h = self.blocks(h, mask=mask, is_causal=True)
            return self.head(self.ln_f(h))

    return _CausalByteLM()


def _sample_batch(
    data: Any,
    *,
    batch_size: int,
    seq_len: int,
    gen: Any,
    device: Any,
) -> tuple[Any, Any]:
    import torch

    max_start = int(data.numel()) - seq_len - 1
    starts = torch.randint(0, max_start, (batch_size,), generator=gen)
    offsets = torch.arange(seq_len + 1)
    idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
    chunks = data[idx].to(device=device, dtype=torch.long, non_blocking=True)
    return chunks[:, :-1], chunks[:, 1:]


def _build_fixed_val_batches(
    val_data: Any,
    *,
    num_batches: int,
    batch_size: int,
    seq_len: int,
    device: Any,
) -> list[tuple[Any, Any]]:
    import torch

    gen = torch.Generator().manual_seed(99991)
    return [
        _sample_batch(val_data, batch_size=batch_size, seq_len=seq_len, gen=gen, device=device)
        for _ in range(num_batches)
    ]


def _run_one(
    *,
    regime: str,
    policy: str,
    seed: int,
    train_data: Any,
    val_batches: list[tuple[Any, Any]],
    steps: int,
    eval_every: int,
    batch_size: int,
    seq_len: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
    device: Any,
    use_bf16: bool,
) -> RunResult:
    import torch
    from torch import nn

    from wetrain import (
        Experiment,
        InterventionPolicy,
        PlateauLRDecayAgent,
        StageMachineAgent,
    )

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = _build_causal_lm(max_seq_len=seq_len).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=0.01)
    batch_gen = torch.Generator().manual_seed(seed + 10_000)

    def _eval_val_loss() -> float:
        model.eval()
        total = 0.0
        with torch.no_grad():
            for vx, vy in val_batches:
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(vx)
                    loss = nn.functional.cross_entropy(logits.reshape(-1, 256), vy.reshape(-1))
                total += float(loss.detach().cpu().item())
        model.train()
        return total / max(1, len(val_batches))

    adapter = None
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"wetrain-real-{policy}-")
    eval_cadence_only = policy == "wetrain_stage_eval_cadence"
    try:
        if policy in {"wetrain_plateau", "wetrain_stage_machine", "wetrain_stage_eval_cadence"}:
            eff_warmup = max(1, warmup_steps // eval_every) if eval_cadence_only else warmup_steps
            eff_cooldown = 2 if eval_cadence_only else eval_every
            exp = (
                Experiment(f"real-lm-{regime}-{policy}-s{seed}", artifact_dir=Path(tmp_ctx.name), enable_checkpoints=False)
                .model("causal_byte_lm_11m", seed=seed)
                .optimizer("adamw", learning_rate=base_lr)
                .goal(primary_metric="val_loss", direction="min", target=0.0, max_steps=steps)
            )
            if policy == "wetrain_plateau":
                exp.interventions(
                    InterventionPolicy.learning_rate(
                        max_calls=max(8, steps // 10),
                        cooldown_steps=eff_cooldown,
                        min_lr=min_lr,
                        max_lr=base_lr * 1.5,
                    )
                )
                exp.agent(
                    PlateauLRDecayAgent(
                        metric="val_loss",
                        patience=3,
                        factor=0.5,
                        min_lr=min_lr,
                        cooldown_steps=eff_cooldown,
                        min_steps=warmup_steps + eval_every,
                    )
                )
            else:
                exp.interventions(
                    InterventionPolicy.stage_machine(
                        max_calls=max(8, steps // 10) + warmup_steps,
                        min_lr=min_lr,
                        max_lr=base_lr * 1.5,
                    )
                )
                exp.agent(
                    StageMachineAgent(
                        metric="val_loss",
                        warmup_steps=eff_warmup,
                        target_lr=base_lr,
                        min_lr=min_lr,
                        plateau_patience=3,
                        enable_mild_reduce=True,
                        mild_factor=0.5,
                        aggressive_factor=0.5,
                        cooldown_steps=eff_cooldown,
                    )
                )
            adapter = exp.foreign_adapter(optimizer=optimizer)

        best_val = float("inf")
        last_val = float("inf")
        consumed_lrs: list[float] = []
        diverged = False

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        model.train()
        for step in range(1, steps + 1):
            if policy == "cosine":
                lr = _cosine_lr(step, total_steps=steps, base_lr=base_lr, min_lr=min_lr, warmup_steps=warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr
            elif policy == "wsd":
                lr = _wsd_lr(step, total_steps=steps, base_lr=base_lr, min_lr=min_lr, warmup_steps=warmup_steps)
                for group in optimizer.param_groups:
                    group["lr"] = lr

            consumed_lrs.append(float(optimizer.param_groups[0]["lr"]))
            bx, by = _sample_batch(train_data, batch_size=batch_size, seq_len=seq_len, gen=batch_gen, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(bx)
                loss = nn.functional.cross_entropy(logits.reshape(-1, 256), by.reshape(-1))
            loss_val = float(loss.detach().cpu().item())
            if not math.isfinite(loss_val):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            is_eval_step = step % eval_every == 0 or step == steps
            metrics: dict[str, float] = {"loss": loss_val}
            if is_eval_step:
                last_val = _eval_val_loss()
                if math.isfinite(last_val) and last_val < best_val:
                    best_val = last_val
                metrics["val_loss"] = last_val

            if adapter is not None and (not eval_cadence_only or is_eval_step):
                report_idx = (step // eval_every) if eval_cadence_only else step
                res = adapter.report_step(metrics, step=max(1, report_idx))
                if res.should_stop:
                    break

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = max(1e-6, time.perf_counter() - t0)

        interventions = 0
        if adapter is not None:
            interventions = int(sum(adapter.bridge.intervention_tracker.counts.values()))
            adapter.finish()

        done_steps = len(consumed_lrs)
        tokens = done_steps * batch_size * seq_len
        return RunResult(
            regime=regime,
            policy=policy,
            seed=seed,
            base_lr=base_lr,
            best_val_loss=best_val,
            final_val_loss=last_val,
            best_val_bpb=best_val / math.log(2.0) if math.isfinite(best_val) else float("inf"),
            steps=done_steps,
            tokens_processed=tokens,
            wall_seconds=elapsed,
            tokens_per_sec=tokens / elapsed,
            interventions=interventions,
            consumed_lr_min=min(consumed_lrs) if consumed_lrs else base_lr,
            consumed_lr_max=max(consumed_lrs) if consumed_lrs else base_lr,
            diverged=diverged,
        )
    finally:
        tmp_ctx.cleanup()


def _summarize_regime(runs: list[RunResult]) -> dict[str, Any]:
    by_policy: dict[str, list[RunResult]] = {}
    for r in runs:
        by_policy.setdefault(r.policy, []).append(r)

    summary: dict[str, Any] = {}
    for policy, group in by_policy.items():
        bests = [r.best_val_loss for r in group if math.isfinite(r.best_val_loss)]
        finals = [r.final_val_loss for r in group if math.isfinite(r.final_val_loss)]
        bpbs = [r.best_val_bpb for r in group if math.isfinite(r.best_val_bpb)]
        summary[policy] = {
            "n_seeds": len(group),
            "diverged_count": sum(1 for r in group if r.diverged),
            "mean_best_val_loss": round(statistics.mean(bests), 5) if bests else None,
            "std_best_val_loss": round(statistics.stdev(bests), 5) if len(bests) > 1 else 0.0,
            "mean_final_val_loss": round(statistics.mean(finals), 5) if finals else None,
            "mean_best_val_bpb": round(statistics.mean(bpbs), 5) if bpbs else None,
            "mean_tokens_per_sec": round(statistics.mean(r.tokens_per_sec for r in group), 1),
            "mean_wall_seconds": round(statistics.mean(r.wall_seconds for r in group), 2),
            "mean_interventions": round(statistics.mean(r.interventions for r in group), 2),
        }

    paired: dict[str, Any] = {}
    for wt in ("wetrain_plateau", "wetrain_stage_machine", "wetrain_stage_eval_cadence"):
        if wt not in by_policy:
            continue
        wt_by_seed = {r.seed: r.best_val_loss for r in by_policy[wt]}
        for base in ("cosine", "wsd"):
            if base not in by_policy:
                continue
            base_by_seed = {r.seed: r.best_val_loss for r in by_policy[base]}
            common = sorted(set(wt_by_seed) & set(base_by_seed))
            wins = sum(1 for s in common if wt_by_seed[s] < base_by_seed[s])
            deltas = [wt_by_seed[s] - base_by_seed[s] for s in common if math.isfinite(wt_by_seed[s]) and math.isfinite(base_by_seed[s])]
            paired[f"{wt}_vs_{base}"] = {
                "wins": wins,
                "total": len(common),
                "mean_delta_val_loss": round(statistics.mean(deltas), 5) if deltas else None,
            }

    return {"summary": summary, "paired": paired, "runs": [asdict(r) for r in runs]}


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-corpus Causal Transformer LM benchmark.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--val-batches", type=int, default=16)
    parser.add_argument("--seeds", default="7,11,19")
    parser.add_argument("--regime", choices=("standard", "aggressive_lr", "both"), default="both")
    parser.add_argument("--standard-lr", type=float, default=1e-3)
    parser.add_argument("--aggressive-lr", type=float, default=4e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    import torch

    device = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    use_bf16 = bool(args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    train_bytes, val_bytes, corpus_meta = _load_stdlib_corpus()
    train_data = torch.tensor(list(train_bytes), dtype=torch.uint8)
    val_data = torch.tensor(list(val_bytes), dtype=torch.uint8)
    val_batches = _build_fixed_val_batches(
        val_data,
        num_batches=args.val_batches,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        device=device,
    )

    tmp_model = _build_causal_lm(max_seq_len=args.seq_len)
    param_count = sum(p.numel() for p in tmp_model.parameters())
    del tmp_model

    regimes = [("standard", args.standard_lr), ("aggressive_lr", args.aggressive_lr)]
    if args.regime != "both":
        regimes = [r for r in regimes if r[0] == args.regime]

    policies = ("cosine", "wsd", "wetrain_plateau", "wetrain_stage_machine", "wetrain_stage_eval_cadence")
    results_by_regime: dict[str, Any] = {}
    for regime_name, base_lr in regimes:
        runs: list[RunResult] = []
        for seed in seeds:
            for policy in policies:
                runs.append(
                    _run_one(
                        regime=regime_name,
                        policy=policy,
                        seed=seed,
                        train_data=train_data,
                        val_batches=val_batches,
                        steps=args.steps,
                        eval_every=args.eval_every,
                        batch_size=args.batch_size,
                        seq_len=args.seq_len,
                        base_lr=base_lr,
                        min_lr=args.min_lr,
                        warmup_steps=args.warmup_steps,
                        device=device,
                        use_bf16=use_bf16,
                    )
                )
        results_by_regime[regime_name] = _summarize_regime(runs)

    payload = {
        "environment": {
            "hostname": platform.node(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "bf16": use_bf16,
        },
        "model": {
            "name": "causal_byte_transformer_lm_6L_384d",
            "param_count": param_count,
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "steps": args.steps,
            "tokens_per_run": args.steps * args.batch_size * args.seq_len,
        },
        "corpus": corpus_meta,
        "seeds": seeds,
        "regimes": results_by_regime,
    }

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"Real-Corpus Causal LM ({param_count:,} params, {corpus_meta['train_bytes']:,} train bytes / "
            f"{corpus_meta['val_bytes']:,} val bytes) on {payload['environment']['gpu_name'] or device}"
        )
        for regime_name, rdata in results_by_regime.items():
            print(f"\n=== Regime: {regime_name} ===")
            for pol, stats in rdata["summary"].items():
                print(
                    f"  {pol:22s} | best_val={stats['mean_best_val_loss']}±{stats['std_best_val_loss']} "
                    f"(bpb={stats['mean_best_val_bpb']}) | final={stats['mean_final_val_loss']} | "
                    f"tok/s={stats['mean_tokens_per_sec']} | intv={stats['mean_interventions']}"
                )
            for k, p in rdata["paired"].items():
                print(f"  paired {k}: {p['wins']}/{p['total']} wins (mean delta={p['mean_delta_val_loss']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
