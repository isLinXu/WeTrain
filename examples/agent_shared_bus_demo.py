"""Demonstrate SharedAgentBus: StageMachine publishes phase, peer agent consumes it."""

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
    SharedPhaseAwareLRAgent,
    StageMachineAgent,
)
from wetrain.integrations import PyTorchLoopAdapter


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)

    torch.manual_seed(3)
    x = torch.linspace(-1.0, 1.0, 80).unsqueeze(1)
    y = 1.25 * x + 0.1
    loader = DataLoader(TensorDataset(x, y), batch_size=16, shuffle=True)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.MSELoss()

    stage = StageMachineAgent(
        warmup_steps=6,
        plateau_patience=4,
        recover_patience=4,
        aggressive_factor=0.5,
        cooldown_steps=1,
        target_lr=0.05,
        start_lr=0.005,
        min_delta=1e-4,
    )
    # Consumes shared stage_machine snapshots; does not call StageMachine directly.
    peer = SharedPhaseAwareLRAgent(
        allowed_phases=("plateau_watch",),
        reduce_factor=0.5,
        min_stall_steps=2,
        min_lr=1e-5,
    )

    exp = (
        Experiment("agent-shared-bus-demo")
        .artifacts(args.root)
        .optimizer("sgd", learning_rate=0.05)
        .goal(primary_metric="loss", direction="min", target=1e-4, max_steps=48)
        .interventions(
            InterventionPolicy.learning_rate(max_calls=16, cooldown_steps=1, min_lr=1e-5, max_lr=0.2)
        )
        .agent(stage)
        .agent(peer)
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    adapter = PyTorchLoopAdapter(bridge=exp.bridge(), optimizer=optimizer)

    step = 0
    for epoch in range(10):
        for inputs, targets in loader:
            step += 1
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()
            result = adapter.report_step(
                {"loss": float(loss.detach())},
                step=step,
                epoch=epoch,
                learning_rate=optimizer.param_groups[0]["lr"],
            )
            if result.should_stop:
                break
        else:
            continue
        break

    final = adapter.finish()
    shared = final.state.diagnostics.get("agent_shared", {})
    shared_meta = final.state.diagnostics.get("agent_shared_meta", {})
    stage_diag = final.state.diagnostics.get("stage_machine", {})
    print(f"status={final.state.status}")
    print(f"steps={final.state.step}")
    print(f"final_lr={optimizer.param_groups[0]['lr']:.6f}")
    print(f"policy_phase={stage_diag.get('phase')}")
    print(f"shared_topics={list(shared.keys())}")
    print(f"shared_schema_version={shared_meta.get('schema_version')}")
    print(f"shared_rejected={shared_meta.get('rejected_count')}")
    if "stage_machine" in shared:
        print(f"shared_stage_agents={list(shared['stage_machine'].keys())}")
    print("timeline:")
    for line in final.events.timeline()[-8:]:
        print(f"  {line}")


if __name__ == "__main__":
    main(sys.argv[1:])
