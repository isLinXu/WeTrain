#!/usr/bin/env python3
"""ModelScope Twinkle + WeTrain Control-Plane Integration Demo.

Demonstrates how WeTrain wraps a Tinker-compatible ModelScope ``Twinkle``
``TrainingClient`` (``forward_backward`` -> ``PreCommitGate`` -> ``optim_step``
+ ``save_state`` / ``load_state`` Ping-Pong safe anchors).

Runs offline with a faithful simulated ``TwinkleTrainingClient`` by default
(zero GPU / API key required). To target a real Twinkle server, initialize
``tinker.ServiceClient`` via ``modelscope.twinkle.init_tinker_client()`` and
pass ``training_client`` & ``adam_params_cls=tinker.types.AdamParams`` to
``adapter.run_governed_step(...)``.

Run::

    PYTHONPATH=src python examples/twinkle_wetrain_demo.py
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import build_twinkle_adapter


@dataclass
class _ImmediateFuture:
    value: Any

    def result(self) -> Any:
        return self.value


@dataclass
class _SimOutput:
    metrics: dict[str, float]


@dataclass
class _SimSavedState:
    path: str


class _SimulatedTwinkleClient:
    """Faithful mock of ModelScope Twinkle's Tinker-compatible TrainingClient."""

    def __init__(self) -> None:
        self.optim_steps = 0
        self.saved_anchors: list[str] = []
        self.restored_anchors: list[str] = []
        self.lrs_seen: list[float] = []

    def forward_backward(self, data: dict[str, Any], loss_fn: str = "cross_entropy") -> _ImmediateFuture:
        del loss_fn
        return _ImmediateFuture(_SimOutput(metrics=dict(data["metrics"])))

    def optim_step(self, adam_params: Any) -> _ImmediateFuture:
        self.optim_steps += 1
        self.lrs_seen.append(float(adam_params.learning_rate))
        return _ImmediateFuture(_SimOutput(metrics={"optim/step": float(self.optim_steps)}))

    def save_state(self, name: str) -> _ImmediateFuture:
        uri = f"twinkle://lora-pool/tenant-demo/{name}"
        self.saved_anchors.append(uri)
        return _ImmediateFuture(_SimSavedState(path=uri))

    def load_state(self, path: str) -> _ImmediateFuture:
        self.restored_anchors.append(path)
        return _ImmediateFuture({"restored": path})


def main() -> int:
    client = _SimulatedTwinkleClient()
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10, kl_metric="kl", anchor_interval_steps=2))
    init_anchor = client.save_state("init-anchor").result().path
    gate.record_anchor(step=0, path=init_anchor)

    with tempfile.TemporaryDirectory(prefix="wetrain_twinkle_demo_") as tmp:
        exp = (
            Experiment("twinkle-lora-grpo", artifact_dir=Path(tmp), enable_checkpoints=False)
            .model("ms://Qwen/Qwen3-8B")
            .optimizer("adamw", learning_rate=2e-4)
            .goal(primary_metric="reward", direction="max", target=1.0, max_steps=10)
            .interventions(
                InterventionPolicy.learning_rate(max_calls=3, cooldown_steps=0, min_lr=5e-5, max_lr=2e-4)
            )
            .agent(KLDivergenceGuard(max_kl=0.10, metric="kl", reduce_factor=0.5, min_lr=5e-5, cooldown_steps=0))
        )
        adapter = build_twinkle_adapter(exp.bridge(), learning_rate=2e-4, pre_commit_gate=gate)

        batches = [
            {"metrics": {"loss:mean": 0.65, "kl:mean": 0.02, "reward:mean": 0.55}},
            {"metrics": {"loss:mean": 0.58, "kl:mean": 0.03, "reward:mean": 0.62}},
            {"metrics": {"loss:mean": 18.5, "kl:mean": 14.2, "reward:mean": 0.12}},  # toxic spike!
            {"metrics": {"loss:mean": 0.54, "kl:mean": 0.03, "reward:mean": 0.68}},
        ]
        outcomes = []
        for idx, batch in enumerate(batches, start=1):
            out = adapter.run_governed_step(client, batch, "cross_entropy", step=idx)
            outcomes.append(
                {
                    "step": out["step"],
                    "committed": out["committed"],
                    "rolled_back": out["rolled_back"],
                    "anchor_saved": out["anchor_saved"],
                    "learning_rate": out["learning_rate"],
                }
            )
        adapter.finish()

    summary = {
        "mode": "simulated_twinkle_client",
        "optim_steps_applied": client.optim_steps,
        "saved_anchors": client.saved_anchors,
        "restored_anchors": client.restored_anchors,
        "lrs_seen_by_server": client.lrs_seen,
        "outcomes": outcomes,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
