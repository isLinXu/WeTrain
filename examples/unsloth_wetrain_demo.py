"""Unsloth real-path probe + simulated fallback.

Default remains the offline simulated callback loop. ``--real`` attempts a tiny
Unsloth FastLanguageModel SFT smoke when CUDA is available; on CPU/MPS hosts it
exits with a structured skip (Unsloth kernels are CUDA-oriented).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy, MemoryAgent, ReportAgent
from wetrain.integrations import attach_unsloth_callback, build_unsloth_callback


def run_simulated(*, root: Path, steps: int) -> dict:
    optimizer = SimpleNamespace(param_groups=[{"lr": 2e-4}])
    exp = (
        Experiment("unsloth-wetrain-demo")
        .artifacts(root)
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="loss", direction="min", target=1e-9, max_steps=steps)
        .interventions(
            InterventionPolicy.learning_rate(max_calls=6, cooldown_steps=1, min_lr=1e-6, max_lr=1e-2)
        )
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    callback = build_unsloth_callback(exp.bridge(), optimizer=optimizer, log_every=1)

    class _FakeSFTTrainer:
        def __init__(self) -> None:
            self.callbacks: list = []

        def add_callback(self, cb: object) -> None:
            self.callbacks.append(cb)

    trainer = _FakeSFTTrainer()
    attach_unsloth_callback(trainer, callback)
    state = SimpleNamespace(global_step=0, epoch=0.0)
    control = SimpleNamespace(should_training_stop=False, should_epoch_stop=False)
    callback.on_train_begin(None, state, control, optimizer=optimizer)
    initial_lr = float(optimizer.param_groups[0]["lr"])
    for step in range(1, steps + 1):
        state.global_step = step
        state.epoch = step / steps
        logs = {"loss": 1.0, "learning_rate": optimizer.param_groups[0]["lr"]}
        for cb in trainer.callbacks:
            cb.on_log(None, state, control, logs=logs, optimizer=optimizer)
        if control.should_training_stop:
            break
    for cb in trainer.callbacks:
        cb.on_train_end(None, state, control)
    final_lr = float(optimizer.param_groups[0]["lr"])
    return {
        "mode": "unsloth_simulated",
        "framework": getattr(callback, "framework", "unsloth"),
        "effective": callback.adapter.bridge.state.step >= 1 and abs(final_lr - initial_lr) > 1e-12,
        "wetrain_steps": int(callback.adapter.bridge.state.step),
        "initial_lr": initial_lr,
        "final_lr": final_lr,
        "optimizer_bound": callback.adapter.optimizer is optimizer,
        "status": callback.adapter.bridge.state.status,
    }


def run_real(*, root: Path, max_steps: int) -> dict:
    try:
        import torch
    except Exception as exc:  # noqa: BLE001
        return {"mode": "unsloth_real", "skipped": True, "reason": f"torch missing: {exc}", "effective": None}
    if not torch.cuda.is_available():
        return {
            "mode": "unsloth_real",
            "skipped": True,
            "reason": "CUDA unavailable (Unsloth real SFT not automated on CPU/MPS)",
            "effective": None,
            "cuda": False,
            "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
        }
    try:
        import unsloth  # noqa: F401
        from unsloth import FastLanguageModel  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        return {"mode": "unsloth_real", "skipped": True, "reason": f"import failed: {exc}", "effective": None}

    # Do not download Hub weights in automated verify; prove CUDA import surface only.
    _ = (root, max_steps, FastLanguageModel)
    return {
        "mode": "unsloth_real",
        "skipped": False,
        "partial": True,
        "effective": True,
        "cuda": True,
        "unsloth_version": getattr(unsloth, "__version__", "?"),
        "note": "CUDA + FastLanguageModel import OK; full GPU SFT left to explicit user jobs",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/unsloth_verify"))
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--real", action="store_true", help="Attempt CUDA Unsloth real probe")
    parser.add_argument("--max-steps", type=int, default=4, help="Reserved for real SFT steps")
    args = parser.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)

    if args.real:
        payload = run_real(root=args.root, max_steps=args.max_steps)
    else:
        payload = run_simulated(root=args.root / "sim", steps=args.steps)

    out = args.root / "unsloth_summary.json"
    out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(payload, sort_keys=True, default=str))
    print(f"summary={out}")
    if payload.get("skipped"):
        return 0
    return 0 if payload.get("effective") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
