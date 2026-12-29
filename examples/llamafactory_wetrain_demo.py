"""LLaMA-Factory / HF-Trainer style WeTrain demo (offline, no LLaMA-Factory install).

Simulates TrainerCallback.on_log. With real LLaMA-Factory / HF Trainer, pass the
same callback via ``trainer.add_callback(build_llamafactory_callback(...))``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy, MemoryAgent, ReportAgent
from wetrain.integrations import attach_hf_trainer_callback, build_llamafactory_callback


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args(argv)

    optimizer = SimpleNamespace(param_groups=[{"lr": 2e-4}])
    exp = (
        Experiment("llamafactory-wetrain-demo")
        .artifacts(args.root)
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="loss", direction="min", target=1e-9, max_steps=args.steps)
        .interventions(
            InterventionPolicy.learning_rate(max_calls=6, cooldown_steps=1, min_lr=1e-6, max_lr=1e-2)
        )
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    callback = build_llamafactory_callback(exp.bridge(), optimizer=optimizer, log_every=1)

    class _FakeHFTrainer:
        def __init__(self) -> None:
            self.callbacks: list = []

        def add_callback(self, cb: object) -> None:
            self.callbacks.append(cb)

    trainer = _FakeHFTrainer()
    attach_hf_trainer_callback(trainer, callback)

    state = SimpleNamespace(global_step=0, epoch=0.0)
    control = SimpleNamespace(should_training_stop=False, should_epoch_stop=False)
    callback.on_train_begin(None, state, control, optimizer=optimizer)

    for step in range(1, args.steps + 1):
        state.global_step = step
        state.epoch = step / args.steps
        logs = {"loss": 1.0, "learning_rate": optimizer.param_groups[0]["lr"], "grad_norm": 0.4}
        for cb in trainer.callbacks:
            cb.on_log(None, state, control, logs=logs, optimizer=optimizer)
        if control.should_training_stop:
            break

    for cb in trainer.callbacks:
        cb.on_train_end(None, state, control)

    print(f"framework=llamafactory_sim status={callback.adapter.bridge.state.status}")
    print(f"steps={callback.adapter.bridge.state.step}")
    print(f"final_lr={optimizer.param_groups[0]['lr']:.8f}")
    print(f"callback_framework={getattr(callback, 'framework', '?')}")
    print("timeline:")
    for line in callback.adapter.bridge.event_log.timeline()[-8:]:
        print(f"  {line}")


if __name__ == "__main__":
    main(sys.argv[1:])
