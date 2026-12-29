"""Shared five-step fault experiment for Trainer and SFTTrainer."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from transformers import PrinterCallback, SchedulerType, Trainer

import wetrain

FAULT_STEP = 2


def configure(trainer: Trainer, *, inject: bool, rollback: bool = False) -> Trainer:
    # Keep the trainer clock and scheduler. A constant schedule makes the
    # temporary LR reduction visible even though the first log arrives at step 4.
    trainer.args.max_steps = 5
    trainer.args.logging_steps = 4
    trainer.args.max_grad_norm = 0.0
    trainer.args.lr_scheduler_type = SchedulerType.CONSTANT
    trainer.remove_callback(PrinterCallback)
    if inject:
        attempts = 0

        def inject_fault(optimizer, args, kwargs):
            # Restoring AdamW rewinds its state counter. Count native calls independently.
            nonlocal attempts
            attempts += 1
            if attempts != FAULT_STEP:
                return
            if rollback:
                next(iter(optimizer.state.values()))["exp_avg"].fill_(float("inf"))
            else:
                params = (p for group in optimizer.param_groups for p in group["params"])
                next(p.grad for p in params if p.grad is not None).view(-1)[0] = float("nan")

        # Older Trainer versions lack on_pre_optimizer_step. Hook AdamW directly
        # before Accelerate wraps it, using the same boundary on HF and TRL.
        optimizer = trainer.create_optimizer()
        if rollback:
            optimizer.register_step_post_hook(inject_fault)
        else:
            optimizer.register_step_pre_hook(inject_fault)
    return trainer


def outcome(trainer: Trainer) -> dict[str, Any]:
    # The Trainer may filter non-finite losses from logs, so check the tensors.
    states = list(trainer.optimizer.state.values())
    return {
        "global_step": trainer.state.global_step,
        "optimizer_steps": int(states[0]["step"]),
        "finite_weights": all(torch.isfinite(p).all().item() for p in trainer.model.parameters()),
        "finite_optimizer": all(
            torch.isfinite(value).all().item()
            for state in states
            for value in state.values()
            if torch.is_tensor(value)
        ),
    }


def compare(build_trainer: Callable[[str], Trainer], *, rollback: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {"fault_step": FAULT_STEP}
    with TemporaryDirectory() as folder:
        for arm in ("clean", "baseline", "protected"):
            # Each builder resets its seed and constructs a fresh, local model.
            trainer = configure(build_trainer(str(Path(folder) / arm)), inject=arm != "clean", rollback=rollback)
            if arm == "protected":
                with wetrain.protect(
                    trainer, max_grad_norm=10.0, lr_factor=0.5, recovery_steps=2, rollback=rollback
                ) as guard:
                    trainer.train()
                result["framework"] = guard.framework
                result["guard"] = guard.summary()
            else:
                trainer.train()
            result[arm] = outcome(trainer)
    return result


def display(result: dict[str, Any], fault: str = "NaN gradient") -> None:
    print(f"{result['framework']} | {fault} at step {result['fault_step']} in both fault runs")
    print("Run             Trainer steps   AdamW steps   Weights finite   AdamW state finite")
    for name in ("clean", "baseline", "protected"):
        arm = result[name]
        print(
            f"{name:<16}{arm['global_step']:<16}{arm['optimizer_steps']:<14}"
            f"{str(arm['finite_weights']):<17}{arm['finite_optimizer']}"
        )
    history = result["guard"]["history"]
    for row in history:
        if row["status"] != "committed":
            print(f"Step {row['step']} {row['status']} ({row['reason']})")
    print("LR scale after fault", [row["lr_scale"] for row in history if row["step"] > result["fault_step"]])
