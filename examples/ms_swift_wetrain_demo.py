"""MS-Swift + WeTrain verification.

Paths:
1. Simulated callback loop (default)
2. ``--register`` into ``swift.callbacks.mapping.callbacks_map``
3. ``--trainer-real``: real transformers.Trainer with ``build_ms_swift_callback``
   (same protocol MS-Swift uses; proves real callback + LR write-back)

Examples::

    PYTHONPATH=src python examples/ms_swift_wetrain_demo.py --ab
    PYTHONPATH=src python examples/ms_swift_wetrain_demo.py --register
    PYTHONPATH=src python examples/ms_swift_wetrain_demo.py --trainer-real --ab --max-steps 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from wetrain import (
    AdaptiveLRAgent,
    Experiment,
    InterventionPolicy,
    MemoryAgent,
    ReportAgent,
    StageMachineAgent,
)
from wetrain.integrations import (
    SWIFT_CALLBACK_KEY,
    HoldLRScheduler,
    attach_ms_swift_callback,
    build_ms_swift_callback,
    register_ms_swift_callback,
)


def run_simulated(*, root: Path, steps: int, govern: bool, name: str) -> dict[str, Any]:
    lr = 1e-4
    optimizer = SimpleNamespace(param_groups=[{"lr": lr}])
    builder = (
        Experiment(name)
        .artifacts(root / name)
        .optimizer("adamw", learning_rate=lr)
        .goal(primary_metric="loss", direction="min", target=1e-9, max_steps=steps)
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    if govern:
        builder = builder.interventions(
            InterventionPolicy.learning_rate(max_calls=6, cooldown_steps=1, min_lr=1e-7, max_lr=1e-2)
        ).agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
    callback = build_ms_swift_callback(builder.bridge(), optimizer=optimizer, log_every=1)

    class _FakeSwiftTrainer:
        def __init__(self) -> None:
            self.callbacks: list = []

        def add_callback(self, cb: object) -> None:
            self.callbacks.append(cb)

    trainer = _FakeSwiftTrainer()
    attach_ms_swift_callback(trainer, callback)
    state = SimpleNamespace(global_step=0, epoch=0.0)
    control = SimpleNamespace(should_training_stop=False, should_epoch_stop=False)
    callback.on_train_begin(None, state, control, optimizer=optimizer)
    for step in range(1, steps + 1):
        state.global_step = step
        state.epoch = step / steps
        logs = {"loss": 0.9, "learning_rate": optimizer.param_groups[0]["lr"], "grad_norm": 0.5}
        for cb in trainer.callbacks:
            cb.on_log(None, state, control, logs=logs, optimizer=optimizer)
        if control.should_training_stop:
            break
    for cb in trainer.callbacks:
        cb.on_train_end(None, state, control)
    final_lr = float(optimizer.param_groups[0]["lr"])
    return {
        "name": name,
        "mode": "ms_swift_simulated",
        "govern": govern,
        "framework": getattr(callback, "framework", "ms_swift"),
        "wetrain_steps": int(callback.adapter.bridge.state.step),
        "initial_lr": lr,
        "final_lr": final_lr,
        "lr_changed": abs(final_lr - lr) > 1e-12,
        "optimizer_bound": callback.adapter.optimizer is optimizer,
        "status": callback.adapter.bridge.state.status,
    }


def run_trainer_real(*, root: Path, max_steps: int, lr: float, govern: bool, name: str) -> dict[str, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import Dataset
        from transformers import Trainer, TrainingArguments  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("torch and transformers required for --trainer-real") from exc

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

    torch.manual_seed(0)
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
        builder = builder.interventions(
            InterventionPolicy.learning_rate(
                max_calls=max(max_steps * 2, 12),
                cooldown_steps=1,
                min_lr=1e-6,
                max_lr=max(lr * 10.0, 1e-1),
            )
        ).agent(
            StageMachineAgent(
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
    callback = build_ms_swift_callback(builder.bridge(), optimizer=optimizer, log_every=1)
    args = TrainingArguments(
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
        seed=0,
        disable_tqdm=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        callbacks=[callback],
        optimizers=(optimizer, HoldLRScheduler(optimizer)),
    )
    result = trainer.train()
    final_lr = float(optimizer.param_groups[0]["lr"])
    lr_hist = [
        float(row["learning_rate"])
        for row in (getattr(trainer.state, "log_history", None) or [])
        if isinstance(row, dict) and isinstance(row.get("learning_rate"), (int, float))
    ]
    lr_changed = abs(final_lr - lr) > 1e-12 or any(abs(v - lr) > 1e-12 for v in lr_hist)
    return {
        "name": name,
        "mode": "ms_swift_trainer_real",
        "govern": govern,
        "framework": getattr(callback, "framework", "ms_swift"),
        "train_loss": float(result.training_loss),
        "wetrain_steps": int(callback.adapter.bridge.state.step),
        "initial_lr": lr,
        "final_lr": final_lr,
        "lr_changed": lr_changed,
        "lr_history": lr_hist,
        "optimizer_bound": callback.adapter.optimizer is optimizer,
        "status": callback.adapter.bridge.state.status,
        "note": "Uses transformers.Trainer + ms_swift framework tag (Swift shares this callback protocol)",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/ms_swift_verify"))
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=12, help="Steps for --trainer-real")
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--ab", action="store_true")
    parser.add_argument("--register", action="store_true")
    parser.add_argument(
        "--trainer-real",
        action="store_true",
        help="Run real HF Trainer with build_ms_swift_callback",
    )
    args = parser.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "architecture": "bridge",
        "swift_key": SWIFT_CALLBACK_KEY,
        "claim": (
            "MS-Swift support is effective for observe + safe LR via shared TrainerCallback. "
            "Full `swift sft` multi-GPU jobs are not automated on this host."
        ),
    }

    if args.register:
        exp = (
            Experiment("ms-swift-register")
            .artifacts(args.root / "register")
            .optimizer("adamw", learning_rate=1e-4)
            .goal(primary_metric="loss", direction="min", max_steps=2)
        )
        try:
            key = register_ms_swift_callback(exp.bridge())
            summary["register"] = {"ok": True, "key": key, "cli_hint": f"swift sft ... --callbacks {key}"}
        except Exception as exc:  # noqa: BLE001
            summary["register"] = {"ok": False, "error": str(exc)}

    runner = run_trainer_real if args.trainer_real else run_simulated
    if args.ab:
        if args.trainer_real:
            baseline = runner(
                root=args.root, max_steps=args.max_steps, lr=args.lr, govern=False, name="baseline_observe"
            )
            governed = runner(
                root=args.root, max_steps=args.max_steps, lr=args.lr, govern=True, name="wetrain_govern"
            )
        else:
            baseline = runner(root=args.root, steps=args.steps, govern=False, name="baseline_observe")
            governed = runner(root=args.root, steps=args.steps, govern=True, name="wetrain_govern")
        checks = {
            "both_observed": baseline["wetrain_steps"] >= 1 and governed["wetrain_steps"] >= 1,
            "optimizer_bound": baseline["optimizer_bound"] and governed["optimizer_bound"],
            "baseline_lr_stable": not baseline["lr_changed"],
            "wetrain_intervened": governed["lr_changed"],
            "framework_tag_ms_swift": baseline["framework"] == "ms_swift"
            and governed["framework"] == "ms_swift",
        }
        summary.update(
            {
                "mode": governed["mode"],
                "ab": True,
                "arms": {"baseline_observe": baseline, "wetrain_govern": governed},
                "checks": checks,
                "effective": all(checks.values()),
            }
        )
    else:
        if args.trainer_real:
            arm = runner(
                root=args.root, max_steps=args.max_steps, lr=args.lr, govern=True, name="wetrain_govern"
            )
        else:
            arm = runner(root=args.root, steps=args.steps, govern=True, name="wetrain_govern")
        summary.update(
            {
                "mode": arm["mode"],
                "ab": False,
                "arms": {"wetrain_govern": arm},
                "effective": arm["wetrain_steps"] >= 1 and arm["optimizer_bound"],
            }
        )

    out = args.root / "ms_swift_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("mode", "ab", "effective", "checks", "register") if k in summary}, default=str))
    print(f"summary={out}")
    if summary.get("ab"):
        for name, arm in summary["arms"].items():
            print(
                f"  {name}: steps={arm['wetrain_steps']} "
                f"lr={arm['initial_lr']:.6g}->{arm['final_lr']:.6g} "
                f"framework={arm['framework']}"
            )
    return 0 if summary.get("effective") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
