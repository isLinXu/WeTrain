"""HuggingFace Transformers Trainer + WeTrain control-plane verification.

Architecture (Bridge, not a Trainer fork):
- transformers.Trainer owns the step loop / native checkpoints
- WeTrain observes via TrainerCallback and may safely sync LR
- Default path is fully offline (tiny local model, no Hub download)

A/B verify (observe-only vs AdaptiveLR)::

    PYTHONPATH=src python examples/hf_trainer_wetrain_demo.py --ab --max-steps 20

Single governed run::

    PYTHONPATH=src python examples/hf_trainer_wetrain_demo.py --max-steps 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import Dataset

from wetrain import (
    Experiment,
    InterventionPolicy,
    MemoryAgent,
    ReportAgent,
    StageMachineAgent,
)
from wetrain.integrations import HoldLRScheduler, build_hf_trainer_callback


class _ToyDataset(Dataset):
    def __init__(self, n: int = 32, seq_len: int = 8) -> None:
        self.n = n
        self.seq_len = seq_len

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        return {
            "input_ids": torch.randint(0, 50, (self.seq_len,), dtype=torch.long),
            "attention_mask": torch.ones(self.seq_len, dtype=torch.long),
            "labels": torch.tensor(idx % 2, dtype=torch.long),
        }


class _TinyClassifier(nn.Module):
    """Minimal Trainer-compatible model with a ``loss`` field on the output."""

    def __init__(self, vocab_size: int = 50, hidden: int = 16, num_labels: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.fc = nn.Linear(hidden, num_labels)

    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        mask = attention_mask.unsqueeze(-1).float() if attention_mask is not None else 1.0
        pooled = (self.embed(input_ids) * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        logits = self.fc(pooled)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
        return {"loss": loss, "logits": logits}


def _require_transformers():
    try:
        from transformers import Trainer, TrainingArguments  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "transformers is required. Install with: pip install 'transformers>=4.40' accelerate"
        ) from exc
    return Trainer, TrainingArguments


def run_arm(
    *,
    name: str,
    root: Path,
    max_steps: int,
    lr: float,
    govern: bool,
    seed: int = 0,
) -> dict[str, Any]:
    Trainer, TrainingArguments = _require_transformers()
    torch.manual_seed(seed)

    arm_root = root / name
    arm_root.mkdir(parents=True, exist_ok=True)
    model = _TinyClassifier()
    dataset = _ToyDataset(n=64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    builder = (
        Experiment(name)
        .artifacts(arm_root)
        .optimizer("adamw", learning_rate=lr)
        .goal(primary_metric="loss", direction="min", target=1e-9, max_steps=max_steps)
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    if govern:
        builder = (
            builder.interventions(
                InterventionPolicy.learning_rate(
                    max_calls=max(max_steps * 2, 12),
                    cooldown_steps=1,
                    min_lr=1e-6,
                    max_lr=max(lr * 10.0, 1e-1),
                )
            )
            .agent(
                StageMachineAgent(
                    # Keep warmup longer than the smoke run so final LR stays off the
                    # TrainingArguments initial value (proves write-back).
                    warmup_steps=max(max_steps * 2, 8),
                    plateau_patience=2,
                    recover_patience=2,
                    aggressive_factor=0.5,
                    cooldown_steps=1,
                    target_lr=lr,
                    start_lr=max(lr * 0.2, 1e-5),
                    min_delta=1e-4,
                )
            )
        )

    callback = build_hf_trainer_callback(builder.bridge(), optimizer=optimizer, log_every=1)
    scheduler = HoldLRScheduler(optimizer)
    training_args = TrainingArguments(
        output_dir=str(arm_root / "hf-out"),
        max_steps=max_steps,
        per_device_train_batch_size=4,
        logging_steps=1,
        learning_rate=lr,
        lr_scheduler_type="constant",
        report_to=[],
        save_strategy="no",
        remove_unused_columns=False,
        use_cpu=True,
        seed=seed,
        data_seed=seed,
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        callbacks=[callback],
        # Pass an explicit hold scheduler; (optimizer, None) lets Trainer create a
        # default scheduler that overwrites WeTrain LR mutations each step.
        optimizers=(optimizer, scheduler),
    )
    train_result = trainer.train()
    bridge = callback.adapter.bridge
    final_lr = float(optimizer.param_groups[0]["lr"])
    metrics = dict(bridge.state.metrics)
    loss_hist = []
    lr_hist = []
    log_hist = getattr(trainer.state, "log_history", None) or []
    for row in log_hist:
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("loss"), (int, float)):
            loss_hist.append(float(row["loss"]))
        if isinstance(row.get("learning_rate"), (int, float)):
            lr_hist.append(float(row["learning_rate"]))

    lr_changed = abs(final_lr - lr) > 1e-12 or (
        bool(lr_hist) and any(abs(value - lr) > 1e-12 for value in lr_hist)
    )

    return {
        "name": name,
        "govern": govern,
        "framework": getattr(callback, "framework", "huggingface"),
        "train_loss": float(train_result.training_loss),
        "final_lr": final_lr,
        "initial_lr": lr,
        "lr_changed": lr_changed,
        "lr_history": lr_hist,
        "optimizer_bound": callback.adapter.optimizer is optimizer,
        "wetrain_status": bridge.state.status,
        "wetrain_steps": int(bridge.state.step),
        "metrics": metrics,
        "loss_history": loss_hist,
        "timeline_tail": list(bridge.event_log.timeline()[-12:]),
        "should_stop_seen": bool(callback.last_result and callback.last_result.should_stop),
        "hold_scheduler": True,
    }


def write_hf_plots(summary: dict[str, Any], root: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    arms = summary.get("arms") or {}

    # Loss curves
    fig, ax = plt.subplots(figsize=(8, 4.5))
    drew = 0
    for key, arm in arms.items():
        hist = arm.get("loss_history") or []
        if not hist:
            continue
        ax.plot(range(1, len(hist) + 1), hist, marker="o", label=key)
        drew += 1
    if drew:
        ax.set_xlabel("log step")
        ax.set_ylabel("train loss")
        ax.set_title("HF Trainer + WeTrain: loss curves")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = plots_dir / "loss_curves.png"
        fig.savefig(path, dpi=140)
        written.append(path)
    plt.close(fig)

    # Final LR bar
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = list(arms)
    initials = [float(arms[k]["initial_lr"]) for k in labels]
    finals = [float(arms[k]["final_lr"]) for k in labels]
    x = range(len(labels))
    width = 0.35
    ax.bar([i - width / 2 for i in x], initials, width, label="initial lr", color="#457b9d")
    ax.bar([i + width / 2 for i in x], finals, width, label="final lr", color="#2a9d8f")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("learning rate")
    ax.set_title("HF Trainer LR: observe-only vs WeTrain govern")
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()
    path = plots_dir / "lr_compare.png"
    fig.savefig(path, dpi=140)
    written.append(path)
    plt.close(fig)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/hf_trainer_verify"))
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--ab", action="store_true", help="Run observe-only vs AdaptiveLR A/B")
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)

    if args.ab:
        baseline = run_arm(
            name="baseline_observe",
            root=args.root,
            max_steps=args.max_steps,
            lr=args.lr,
            govern=False,
            seed=0,
        )
        governed = run_arm(
            name="wetrain_govern",
            root=args.root,
            max_steps=args.max_steps,
            lr=args.lr,
            govern=True,
            seed=0,
        )
        checks = {
            "both_observed": baseline["wetrain_steps"] >= 1 and governed["wetrain_steps"] >= 1,
            "optimizer_bound": baseline["optimizer_bound"] and governed["optimizer_bound"],
            "baseline_lr_stable": not baseline["lr_changed"],
            "wetrain_intervened": governed["lr_changed"],
            "framework_tag_huggingface": baseline["framework"] == "huggingface"
            and governed["framework"] == "huggingface",
        }
        effective = all(checks.values())
        summary = {
            "mode": "transformers_trainer_offline",
            "architecture": "bridge",
            "ab": True,
            "max_steps": args.max_steps,
            "arms": {"baseline_observe": baseline, "wetrain_govern": governed},
            "checks": checks,
            "effective": effective,
            "claim": (
                "WeTrain HF support is effective when the TrainerCallback observes steps, "
                "binds the optimizer, keeps baseline LR stable, and StageMachine changes LR "
                "under InterventionPolicy without HF scheduler overwrite. "
                "Does not claim accuracy gains vs default HF."
            ),
        }
    else:
        arm = run_arm(
            name="wetrain_govern",
            root=args.root,
            max_steps=args.max_steps,
            lr=args.lr,
            govern=True,
            seed=0,
        )
        summary = {
            "mode": "transformers_trainer_offline",
            "architecture": "bridge",
            "ab": False,
            "max_steps": args.max_steps,
            "arms": {"wetrain_govern": arm},
            "effective": arm["wetrain_steps"] >= 1 and arm["optimizer_bound"],
            "claim": "Single governed HF Trainer run observed by WeTrain callback.",
        }

    plot_paths: list[str] = []
    if args.plot:
        try:
            plot_paths = [str(p) for p in write_hf_plots(summary, args.root)]
            summary["plots"] = plot_paths
        except Exception as exc:  # pragma: no cover
            print(f"plot_error={exc}")

    out = args.root / "hf_trainer_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")

    print(f"mode={summary['mode']} ab={summary.get('ab')} effective={summary.get('effective')}")
    print(f"summary={out}")
    if plot_paths:
        print(f"plots={plot_paths}")
    if summary.get("ab"):
        print(f"checks={summary['checks']}")
        for name, arm in summary["arms"].items():
            print(
                f"  {name}: steps={arm['wetrain_steps']} "
                f"train_loss={arm['train_loss']:.6f} "
                f"lr={arm['initial_lr']:.6g}->{arm['final_lr']:.6g} "
                f"status={arm['wetrain_status']}"
            )
    else:
        arm = next(iter(summary["arms"].values()))
        print(f"hf_train_loss={arm['train_loss']:.6f}")
        print(f"wetrain_status={arm['wetrain_status']}")
        print(f"wetrain_steps={arm['wetrain_steps']}")
        print(f"final_lr={arm['final_lr']:.8f}")
        print(f"optimizer_bound={arm['optimizer_bound']}")
        print("timeline:")
        for line in arm["timeline_tail"]:
            print(f"  {line}")
    return 0 if summary.get("effective") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
