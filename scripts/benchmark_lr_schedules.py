#!/usr/bin/env python3
"""Paired multi-seed benchmark: Cosine & WSD schedules vs WeTrain governed Agents.

Compares standard training schedules against WeTrain-governed control under
identical initialization, data order, and step budget:
- ``cosine``: linear warmup + cosine annealing to ``min_lr``
- ``wsd``: Warmup-Stable-Decay (linear warmup -> constant plateau -> linear decay)
- ``wetrain_plateau``: ``PlateauLRDecayAgent`` under ``InterventionPolicy``
- ``wetrain_stage_machine``: ``StageMachineAgent`` under ``InterventionPolicy``

Scope note:
- Built-in tasks (``ill_conditioned_mlp`` and ``tiny_lm``) are fast, deterministic
  workloads for local verification and protocol testing. They do not establish
  large-scale LLM pretraining superiority without running on real large workloads.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class SeedRunMetrics:
    policy: str
    seed: int
    final_val_loss: float
    best_val_loss: float
    steps: int
    interventions: int
    consumed_lr_min: float
    consumed_lr_max: float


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


def _build_task(task: str, seed: int, device: Any) -> tuple[Any, Any, Any, Any]:
    import torch
    from torch import nn

    gen = torch.Generator().manual_seed(seed)
    if task == "tiny_lm":
        vocab, seq_len, n_train, n_val = 32, 16, 256, 64
        # Deterministic Markov-like sequence task with learnable transition structure.
        transition = torch.randn(vocab, vocab, generator=gen) * 1.5
        probs = torch.softmax(transition, dim=-1)

        def sample_seqs(n: int) -> torch.Tensor:
            seqs = torch.zeros((n, seq_len + 1), dtype=torch.long)
            seqs[:, 0] = torch.randint(0, vocab, (n,), generator=gen)
            for t in range(seq_len):
                seqs[:, t + 1] = torch.multinomial(probs[seqs[:, t]], 1, generator=gen).squeeze(-1)
            return seqs

        train_seq = sample_seqs(n_train).to(device)
        val_seq = sample_seqs(n_val).to(device)
        torch.manual_seed(seed)

        class _TinyLM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.emb = nn.Embedding(vocab, 32)
                self.net = nn.Sequential(nn.Linear(32, 64), nn.GELU(), nn.Linear(64, vocab))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.net(self.emb(x))

        model: nn.Module = _TinyLM().to(device)

        def loss_fn(batch_x: torch.Tensor, batch_y: torch.Tensor) -> torch.Tensor:
            logits = model(batch_x)
            return nn.functional.cross_entropy(logits.reshape(-1, vocab), batch_y.reshape(-1))

        return model, (train_seq[:, :-1], train_seq[:, 1:]), (val_seq[:, :-1], val_seq[:, 1:]), loss_fn

    # Default: ill-conditioned nonlinear regression (LR-sensitive landscape).
    n_train, n_val, dim = 256, 128, 16
    scales = torch.logspace(0.0, -1.5, dim)
    w_true = torch.randn(dim, 1, generator=gen) * scales.unsqueeze(-1)
    x_train = (torch.randn(n_train, dim, generator=gen) * scales).to(device)
    y_train = (x_train @ w_true.to(device) + 0.05 * torch.randn(n_train, 1, generator=gen).to(device))
    x_val = (torch.randn(n_val, dim, generator=gen) * scales).to(device)
    y_val = (x_val @ w_true.to(device))
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(dim, 32), nn.ReLU(), nn.Linear(32, 1)).to(device)
    return model, (x_train, y_train), (x_val, y_val), nn.MSELoss()


def _run_one(
    *,
    policy: str,
    task: str,
    seed: int,
    steps: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
    batch_size: int,
    device: Any,
) -> SeedRunMetrics:
    import torch

    from wetrain import (
        Experiment,
        InterventionPolicy,
        PlateauLRDecayAgent,
        StageMachineAgent,
    )

    model, (x_train, y_train), (x_val, y_val), loss_fn = _build_task(task, seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr)
    n_train = x_train.shape[0]
    batch_gen = torch.Generator().manual_seed(seed + 10_000)

    adapter = None
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"wetrain-bench-{policy}-")
    try:
        if policy in {"wetrain_plateau", "wetrain_stage_machine"}:
            exp = (
                Experiment(f"bench-{policy}-s{seed}", artifact_dir=Path(tmp_ctx.name), enable_checkpoints=False)
                .model(task, seed=seed)
                .optimizer("adamw", learning_rate=base_lr)
                .goal(primary_metric="val_loss", direction="min", target=0.0, max_steps=steps)
                .interventions(
                    InterventionPolicy.learning_rate(
                        max_calls=max(4, steps // 5),
                        cooldown_steps=3,
                        min_lr=min_lr,
                        max_lr=base_lr * 2.0,
                    )
                )
            )
            if policy == "wetrain_plateau":
                exp.agent(
                    PlateauLRDecayAgent(
                        metric="val_loss",
                        patience=4,
                        factor=0.5,
                        min_lr=min_lr,
                        cooldown_steps=3,
                    )
                )
            else:
                exp.agent(
                    StageMachineAgent(
                        metric="val_loss",
                        warmup_steps=warmup_steps,
                        target_lr=base_lr,
                        min_lr=min_lr,
                        plateau_patience=5,
                        mild_factor=0.5,
                    )
                )
            adapter = exp.foreign_adapter(optimizer=optimizer)

        best_val = float("inf")
        final_val = float("inf")
        consumed_lrs: list[float] = []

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
            idx = torch.randint(0, n_train, (batch_size,), generator=batch_gen).to(device)
            optimizer.zero_grad()
            loss = loss_fn(x_train[idx], y_train[idx])
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                val_loss = float(loss_fn(x_val, y_val).detach().cpu().item())
            final_val = val_loss
            if val_loss < best_val:
                best_val = val_loss

            if adapter is not None:
                res = adapter.report_step(
                    {"loss": float(loss.detach().cpu().item()), "val_loss": val_loss},
                    step=step,
                )
                if res.should_stop:
                    break

        interventions = 0
        if adapter is not None:
            interventions = int(sum(adapter.bridge.intervention_tracker.counts.values()))
            adapter.finish()

        return SeedRunMetrics(
            policy=policy,
            seed=seed,
            final_val_loss=final_val,
            best_val_loss=best_val,
            steps=len(consumed_lrs),
            interventions=interventions,
            consumed_lr_min=min(consumed_lrs),
            consumed_lr_max=max(consumed_lrs),
        )
    finally:
        tmp_ctx.cleanup()


def _summarize(runs: list[SeedRunMetrics]) -> dict[str, Any]:
    vals = [r.best_val_loss for r in runs]
    finals = [r.final_val_loss for r in runs]
    n = len(vals)
    mean_best = statistics.mean(vals)
    std_best = statistics.stdev(vals) if n > 1 else 0.0
    # 95% normal approximation half-width (adequate for quick screening; report raw seeds too)
    ci95 = 1.96 * std_best / math.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "best_val_loss_mean": mean_best,
        "best_val_loss_std": std_best,
        "best_val_loss_ci95": ci95,
        "final_val_loss_mean": statistics.mean(finals),
        "avg_interventions": statistics.mean(r.interventions for r in runs),
    }


def _run_pure_python_quadratic(
    *,
    policy: str,
    seed: int,
    steps: int,
    base_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> SeedRunMetrics:
    """Zero-dependency ill-conditioned quadratic task for torch-free environments."""
    import random

    from wetrain import Experiment, InterventionPolicy, PlateauLRDecayAgent, StageMachineAgent

    rng = random.Random(seed)
    # 4D ill-conditioned quadratic bowl with curvatures [10.0, 2.0, 0.5, 0.1]
    curvatures = [10.0, 2.0, 0.5, 0.1]
    weights = [rng.uniform(-2.0, 2.0) for _ in curvatures]
    lr = base_lr

    adapter = None
    tmp_ctx = tempfile.TemporaryDirectory(prefix=f"wetrain-bench-{policy}-")
    try:
        if policy in {"wetrain_plateau", "wetrain_stage_machine"}:
            from wetrain.governance.capabilities import LearningRateBinding

            lr_box = {"lr": base_lr}
            binding = LearningRateBinding(
                read=lambda: lr_box["lr"],
                write=lambda val: lr_box.__setitem__("lr", float(val)),
                target="scalar-lr",
            )
            exp = (
                Experiment(f"bench-{policy}-s{seed}", artifact_dir=Path(tmp_ctx.name), enable_checkpoints=False)
                .model("scalar_quadratic", seed=seed)
                .optimizer("sgd", learning_rate=base_lr)
                .goal(primary_metric="val_loss", direction="min", target=0.0, max_steps=steps)
                .interventions(
                    InterventionPolicy.learning_rate(
                        max_calls=max(4, steps // 5),
                        cooldown_steps=3,
                        min_lr=min_lr,
                        max_lr=base_lr * 2.0,
                    )
                )
            )
            if policy == "wetrain_plateau":
                exp.agent(
                    PlateauLRDecayAgent(
                        metric="val_loss",
                        patience=4,
                        factor=0.5,
                        min_lr=min_lr,
                        cooldown_steps=3,
                    )
                )
            else:
                exp.agent(
                    StageMachineAgent(
                        metric="val_loss",
                        warmup_steps=warmup_steps,
                        target_lr=base_lr,
                        min_lr=min_lr,
                        plateau_patience=5,
                        mild_factor=0.5,
                    )
                )
            adapter = exp.foreign_adapter(learning_rate_binding=binding)

        best_val = float("inf")
        final_val = float("inf")
        consumed_lrs: list[float] = []

        for step in range(1, steps + 1):
            if policy == "cosine":
                lr = _cosine_lr(step, total_steps=steps, base_lr=base_lr, min_lr=min_lr, warmup_steps=warmup_steps)
            elif policy == "wsd":
                lr = _wsd_lr(step, total_steps=steps, base_lr=base_lr, min_lr=min_lr, warmup_steps=warmup_steps)
            elif adapter is not None:
                lr = float(adapter.current_learning_rate() or base_lr)

            consumed_lrs.append(lr)
            # Noisy SGD step on sum_i 0.5 * c_i * w_i^2
            train_loss = 0.0
            for i, c in enumerate(curvatures):
                noise = rng.gauss(0.0, 0.05)
                grad = c * weights[i] + noise
                weights[i] -= lr * grad
                train_loss += 0.5 * c * weights[i] * weights[i]
            val_loss = sum(0.5 * c * w * w for c, w in zip(curvatures, weights, strict=True))
            final_val = val_loss
            if val_loss < best_val:
                best_val = val_loss

            if adapter is not None:
                res = adapter.report_step({"loss": train_loss, "val_loss": val_loss}, step=step)
                if res.should_stop:
                    break

        interventions = 0
        if adapter is not None:
            interventions = int(sum(adapter.bridge.intervention_tracker.counts.values()))
            adapter.finish()

        return SeedRunMetrics(
            policy=policy,
            seed=seed,
            final_val_loss=final_val,
            best_val_loss=best_val,
            steps=len(consumed_lrs),
            interventions=interventions,
            consumed_lr_min=min(consumed_lrs),
            consumed_lr_max=max(consumed_lrs),
        )
    finally:
        tmp_ctx.cleanup()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Paired benchmark: Cosine/WSD vs WeTrain Agents.")
    parser.add_argument(
        "--task",
        choices=["scalar_quadratic", "ill_conditioned_mlp", "tiny_lm"],
        default="ill_conditioned_mlp",
    )
    parser.add_argument("--seeds", default="7,11,19,23,29", help="Comma-separated integer seeds.")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--base-lr", type=float, default=0.05)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    policies = ["cosine", "wsd", "wetrain_plateau", "wetrain_stage_machine"]

    torch_version = "not-installed"
    device: Any = args.device
    if args.task != "scalar_quadratic":
        import torch

        torch_version = torch.__version__
        device = torch.device(args.device)

    by_policy: dict[str, list[SeedRunMetrics]] = {p: [] for p in policies}
    for seed in seeds:
        for policy in policies:
            if args.task == "scalar_quadratic":
                run_metrics = _run_pure_python_quadratic(
                    policy=policy,
                    seed=seed,
                    steps=args.steps,
                    base_lr=args.base_lr,
                    min_lr=args.min_lr,
                    warmup_steps=args.warmup_steps,
                )
            else:
                run_metrics = _run_one(
                    policy=policy,
                    task=args.task,
                    seed=seed,
                    steps=args.steps,
                    base_lr=args.base_lr,
                    min_lr=args.min_lr,
                    warmup_steps=args.warmup_steps,
                    batch_size=args.batch_size,
                    device=device,
                )
            by_policy[policy].append(run_metrics)

    summaries = {p: _summarize(runs) for p, runs in by_policy.items()}
    paired_vs_cosine = {}
    paired_vs_wsd = {}
    for p in ("wetrain_plateau", "wetrain_stage_machine"):
        wins_cos = sum(
            1 for a, b in zip(by_policy[p], by_policy["cosine"], strict=True) if a.best_val_loss < b.best_val_loss
        )
        wins_wsd = sum(
            1 for a, b in zip(by_policy[p], by_policy["wsd"], strict=True) if a.best_val_loss < b.best_val_loss
        )
        paired_vs_cosine[p] = {"wins": wins_cos, "total": len(seeds)}
        paired_vs_wsd[p] = {"wins": wins_wsd, "total": len(seeds)}

    report = {
        "scope_note": (
            "Paired synthetic/small-scale benchmark for schedule comparison methodology; "
            "results do not extrapolate to large-scale LLM pretraining without cluster runs."
        ),
        "config": {
            "task": args.task,
            "seeds": seeds,
            "steps": args.steps,
            "base_lr": args.base_lr,
            "min_lr": args.min_lr,
            "warmup_steps": args.warmup_steps,
            "batch_size": args.batch_size,
            "device": str(device),
            "torch": torch_version,
            "python": platform.python_version(),
        },
        "summaries": summaries,
        "paired_win_rate": {"vs_cosine": paired_vs_cosine, "vs_wsd": paired_vs_wsd},
        "runs": {p: [asdict(r) for r in runs] for p, runs in by_policy.items()},
    }

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Task={args.task} | steps={args.steps} | seeds={seeds} | device={device}")
        print(f"{'Policy':24s} | {'Best Val (mean ± 95%CI)':26s} | {'Final Val':10s} | {'Interv.':7s}")
        print("-" * 76)
        for p in policies:
            s = summaries[p]
            print(
                f"{p:24s} | {s['best_val_loss_mean']:10.5f} ± {s['best_val_loss_ci95']:<13.5f} | "
                f"{s['final_val_loss_mean']:10.5f} | {s['avg_interventions']:7.2f}"
            )
        print("\nPaired wins (best_val_loss):")
        for p in ("wetrain_plateau", "wetrain_stage_machine"):
            c = paired_vs_cosine[p]
            w = paired_vs_wsd[p]
            print(f"  {p:24s}: vs cosine {c['wins']}/{c['total']}, vs wsd {w['wins']}/{w['total']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
