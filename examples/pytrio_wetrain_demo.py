#!/usr/bin/env python3
"""PyTRIO + WeTrain thin control-plane demo (simulated by default, zero API key required).

Demonstrates how WeTrain governs a PyTRIO remote post-training loop without
replacing PyTRIO's remote execution primitives (``forward_backward``,
``optim_step``, ``save_state``, ``load_state``):
- Governed LR updates via ``StageMachineAgent`` + ``InterventionPolicy.stage_machine``
- Per-step ``AdamParams`` synthesis via ``adapter.current_adam_params()``
- Paired remote ``save_state`` + local WeTrain sidecar checkpoint & recovery
- Cooperative early stop via ``res.should_stop``

Run locally (simulated client, no ``pytrio`` package or API key needed):
    PYTHONPATH=src python examples/pytrio_wetrain_demo.py

Real PyTRIO wiring sketch (requires ``pip install pytrio`` and ``PYTRIO_API_KEY``):
    import pytrio as trio
    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model="Qwen/Qwen3.5-4B", rank=32
    )
    adapter = build_pytrio_adapter(
        bridge,
        learning_rate=1e-4,
        grad_clip_norm=1.0,
        adam_params_cls=trio.AdamParams,
    )
    for step in range(1, num_steps + 1):
        fwdbwd_future = training_client.forward_backward(batch, loss_fn="cross_entropy")
        optim_future = training_client.optim_step(adapter.current_adam_params())
        res = adapter.report_pytrio_step(fwdbwd_future, optim_future, step=step)
        if res.should_stop:
            break
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wetrain import Experiment, InterventionPolicy, StageMachineAgent
from wetrain.integrations import build_pytrio_adapter


@dataclass
class _ImmediateFuture:
    value: Any

    def result(self) -> Any:
        return self.value


@dataclass
class _SimSaveResult:
    path: str


class _SimulatedPyTRIOClient:
    """Protocol-compatible local stand-in for ``pytrio.TrainingClient``."""

    def __init__(self) -> None:
        self.consumed_lrs: list[float] = []
        self.saved_states: dict[str, dict[str, Any]] = {}
        self.loaded_paths: list[str] = []
        self._step = 0

    def forward_backward(self, batch: Any, loss_fn: str = "cross_entropy") -> _ImmediateFuture:
        self._step += 1
        # Simulate loss decreasing early, then plateauing so StageMachineAgent reduces LR.
        if self._step <= 4:
            loss = 2.5 - 0.25 * self._step
        else:
            loss = 1.50 + 0.002 * (self._step % 2)
        return _ImmediateFuture({"metrics": {"loss": loss, "grad_norm": 0.85}})

    def optim_step(self, adam_params: Any) -> _ImmediateFuture:
        self.consumed_lrs.append(float(adam_params.learning_rate))
        return _ImmediateFuture({"metrics": {"step_applied": 1.0}})

    def save_state(self, name: str) -> _ImmediateFuture:
        remote_path = f"pytrio://sim-cluster/checkpoints/{name}"
        self.saved_states[remote_path] = {"step": self._step}
        return _ImmediateFuture(_SimSaveResult(path=remote_path))

    def load_state(self, path: str) -> _ImmediateFuture:
        self.loaded_paths.append(path)
        return _ImmediateFuture({"restored": path})


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="wetrain-pytrio-demo-") as tmp_dir:
        exp = (
            Experiment("pytrio-sft-demo", artifact_dir=Path(tmp_dir), enable_checkpoints=True)
            .model("qwen3.5-4b-lora", rank=32)
            .optimizer("adamw", learning_rate=1e-4)
            .goal(primary_metric="loss", direction="min", target=0.5, max_steps=12)
            .interventions(InterventionPolicy.stage_machine(max_calls=20, min_lr=1e-5, max_lr=5e-4))
            .agent(
                StageMachineAgent(
                    metric="loss",
                    warmup_steps=3,
                    target_lr=1e-4,
                    min_lr=1e-5,
                    plateau_patience=2,
                    enable_mild_reduce=False,
                    aggressive_factor=0.5,
                    cooldown_steps=1,
                )
            )
        )
        bridge = exp.bridge()
        adapter = build_pytrio_adapter(bridge, learning_rate=1e-4, grad_clip_norm=1.0)
        client = _SimulatedPyTRIOClient()

        for step in range(1, 10):
            fwdbwd_future = client.forward_backward(batch=[{"tokens": [1, 2, 3]}], loss_fn="cross_entropy")
            optim_future = client.optim_step(adapter.current_adam_params())
            res = adapter.report_pytrio_step(fwdbwd_future, optim_future, step=step)
            if step == 5:
                save_res, sidecar = adapter.save_state_and_publish(client, step=step, required=True)
                print(f"[step {step}] paired checkpoint saved: remote={save_res.path} sidecar={sidecar}")
            if res.should_stop:
                break

        adapter.restore_state(client, step=5)
        adapter.finish()

        print("Simulated PyTRIO + WeTrain demo completed.")
        print(f"Consumed LRs: {[round(lr, 7) for lr in client.consumed_lrs]}")
        print(f"Restored remote checkpoints: {client.loaded_paths}")
        print(f"Interventions: {dict(bridge.intervention_tracker.counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
