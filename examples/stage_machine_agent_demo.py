"""Demonstrate StageMachineAgent multi-phase LR policy on a tiny PyTorch loop."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import (
    Experiment,
    InterventionPolicy,
    MemoryAgent,
    ReportAgent,
    StageMachineAgent,
)
from wetrain.integrations import PyTorchLoopAdapter


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    parser.add_argument("--warmup-steps", type=int, default=8)
    parser.add_argument("--plateau-patience", type=int, default=3)
    args = parser.parse_args(argv)

    torch.manual_seed(11)
    x = torch.linspace(-1.0, 1.0, 96).unsqueeze(1)
    y = 1.5 * x - 0.2
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()

    stage_agent = StageMachineAgent(
        warmup_steps=args.warmup_steps,
        plateau_patience=args.plateau_patience,
        recover_patience=4,
        aggressive_factor=0.5,
        min_delta=1e-4,
        min_lr=1e-5,
        cooldown_steps=1,
        target_lr=0.05,
        start_lr=0.005,
    )

    exp = (
        Experiment("stage-machine-demo")
        .artifacts(args.root)
        .optimizer("sgd", learning_rate=0.05)
        .goal(primary_metric="loss", direction="min", target=1e-4, max_steps=64)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=20, cooldown_steps=1, min_lr=1e-5, max_lr=0.2
            )
        )
        .agent(stage_agent)
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    adapter = PyTorchLoopAdapter(bridge=exp.bridge(), optimizer=optimizer)

    step = 0
    for epoch in range(12):
        for inputs, targets in loader:
            step += 1
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            optimizer.step()

            result = adapter.report_step(
                {"loss": float(loss.detach())},
                step=step,
                epoch=epoch,
                learning_rate=optimizer.param_groups[0]["lr"],
                grad_norm=grad_norm,
            )
            if result.should_stop:
                break
        else:
            continue
        break

    final = adapter.finish()
    phase = final.state.diagnostics.get("stage_machine", {})
    print(f"status={final.state.status}")
    print(f"steps={final.state.step}")
    print(f"final_loss={final.state.metric('loss'):.6f}")
    print(f"final_lr={optimizer.param_groups[0]['lr']:.6f}")
    print(f"policy_phase={phase.get('phase')}")
    print(f"phase_history={phase.get('phase_history')}")
    print("timeline:")
    for line in final.events.timeline()[-10:]:
        print(f"  {line}")


if __name__ == "__main__":
    main(sys.argv[1:])
