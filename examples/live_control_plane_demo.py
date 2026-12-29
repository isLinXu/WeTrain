"""Live control-plane run: real Torch training + storage + ArtifactRegistry scan.

Exercises WeTrain as a control plane (not a trainer fork):
- framework-owned tiny SGD loop via PyTorchLoopAdapter
- StageMachineAgent + SharedPhaseAwareLRAgent (SharedAgentBus)
- LocalStorageBackend for checkpoints / memory / manifest mirror
- ArtifactRegistry hybrid local+storage discovery after finish
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import (
    ArtifactRegistry,
    Experiment,
    InterventionPolicy,
    MemoryAgent,
    ReportAgent,
    SharedPhaseAwareLRAgent,
    StageMachineAgent,
    StorageConfig,
)
from wetrain.integrations import PyTorchLoopAdapter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("artifacts/live_control_plane"),
    )
    parser.add_argument("--max-steps", type=int, default=40)
    args = parser.parse_args(argv)

    run_name = "live-control-plane"
    storage_root = args.root / "_storage"
    storage_root.mkdir(parents=True, exist_ok=True)
    storage_cfg = StorageConfig(backend_type="local", root=str(storage_root), extension=".json")

    torch.manual_seed(21)
    x = torch.linspace(-1.0, 1.0, 96).unsqueeze(1)
    y = 1.4 * x + 0.15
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
    peer = SharedPhaseAwareLRAgent(
        allowed_phases=("plateau_watch",),
        reduce_factor=0.5,
        min_stall_steps=2,
        min_lr=1e-5,
    )

    exp = (
        Experiment(run_name)
        .artifacts(args.root)
        .storage(storage_cfg)
        .optimizer("sgd", learning_rate=0.05)
        .goal(primary_metric="loss", direction="min", target=1e-4, max_steps=args.max_steps)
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
    last_loss = None
    for epoch in range(12):
        for inputs, targets in loader:
            step += 1
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            optimizer.step()
            last_loss = float(loss.detach())
            result = adapter.report_step(
                {"loss": last_loss},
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
    storage = storage_cfg.create_backend()
    registry = ArtifactRegistry(args.root, storage=storage)

    shared = final.state.diagnostics.get("agent_shared", {})
    stage_diag = final.state.diagnostics.get("stage_machine", {})
    run = registry.get(run_name)
    index_path = registry.export_index(args.root / "artifact-index.json", mirror_storage=True)

    print("=== live control-plane run ===")
    print(f"status={final.state.status}")
    print(f"steps={final.state.step}")
    print(f"last_loss={last_loss}")
    print(f"final_lr={optimizer.param_groups[0]['lr']:.6f}")
    print(f"weight={model.weight.detach().item():.4f} bias={model.bias.detach().item():.4f}")
    print(f"policy_phase={stage_diag.get('phase')}")
    print(f"shared_topics={sorted(shared.keys())}")
    print(f"governance_present={'governance' in shared}")
    print(f"halt_intent_present={'halt_intent' in shared}")
    print(f"manifest_local={(args.root / run_name / 'manifest.json').exists()}")
    print(f"manifest_storage={storage.exists(f'{run_name}/manifest')}")
    if run is not None:
        print(f"registry_experiment={run.experiment}")
        print(f"registry_remote={run.is_remote}")
        print(f"registry_storage_key={run.storage_key}")
        print(f"registry_location={run.location}")
    print(f"index_path={index_path}")
    print(f"storage_index={storage.exists('artifact-index')}")
    print("timeline_tail:")
    for line in final.events.timeline()[-8:]:
        print(f"  {line}")

    summary = {
        "status": final.state.status,
        "steps": final.state.step,
        "last_loss": last_loss,
        "final_lr": optimizer.param_groups[0]["lr"],
        "phase": stage_diag.get("phase"),
        "shared_topics": sorted(shared.keys()),
        "storage_manifest": storage.exists(f"{run_name}/manifest"),
        "registry_runs": [item["experiment"] for item in registry.summaries()],
    }
    out = args.root / "live_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"summary={out}")
    return 0 if final.state.status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
