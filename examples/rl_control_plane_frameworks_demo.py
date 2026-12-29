#!/usr/bin/env python3
"""Zero-dependency end-to-end demo of WeTrain across 4 major RL/Post-Training frameworks.

Demonstrates how to attach WeTrain's thin control-plane adapters (``verl``, ``trl``,
``openrlhf``, ``torchtune``) with ``PreCommitGate``, ``KLDivergenceGuard``,
``CollapseSpectralMonitor``, ``FlightRecorder``, and zero-GPU ``FlightReplayer``
without requiring Ray, vLLM, DeepSpeed, or GPUs.

Run::

    PYTHONPATH=src python examples/rl_control_plane_frameworks_demo.py --framework all
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.agents import CollapseMonitorConfig, CollapseSpectralMonitor
from wetrain.core.experiment import Experiment
from wetrain.governance import (
    FlightRecorder,
    FlightReplayer,
    PreCommitGate,
    PreCommitGatePolicy,
)
from wetrain.integrations import (
    build_openrlhf_adapter,
    build_torchtune_adapter,
    build_trl_callback,
    build_verl_adapter,
)


class _SimOptimizer:
    def __init__(self, lr: float) -> None:
        self.param_groups = [{"lr": float(lr)}]


def _build_experiment(name: str, root: Path, initial_lr: float) -> Experiment:
    return (
        Experiment(name, artifact_dir=root / name, enable_checkpoints=False)
        .model("sim-qwen35-4b-lora")
        .optimizer("adamw", learning_rate=initial_lr)
        .goal(primary_metric="reward", direction="max", target=1.0, max_steps=10)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=3,
                cooldown_steps=0,
                min_lr=initial_lr * 0.125,
                max_lr=initial_lr * 2.0,
            )
        )
        .agent(
            KLDivergenceGuard(
                max_kl=0.10,
                metric="kl",
                reduce_factor=0.5,
                min_lr=initial_lr * 0.125,
                cooldown_steps=0,
            )
        )
    )


def run_framework_demo(framework: str, root: Path) -> dict[str, Any]:
    initial_lr = 1e-4
    opt = _SimOptimizer(lr=initial_lr)
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10, kl_metric="kl"))
    gate.record_anchor(step=0, path=f"{framework}://anchor-step-0")
    monitor = CollapseSpectralMonitor(CollapseMonitorConfig(min_entropy=0.20))
    exp = _build_experiment(f"demo-{framework}", root, initial_lr)

    flight_path = root / f"{framework}.wtflight.jsonl"
    recorder = FlightRecorder(flight_path)

    if framework == "verl":
        adapter: Any = build_verl_adapter(
            exp.bridge(),
            optimizer=opt,
            pre_commit_gate=gate,
            collapse_monitor=monitor,
        )
        step_stream = [
            (1, {"actor/pg_loss": 0.45, "actor/kl_loss": 0.02, "actor/entropy": 0.95, "critic/score/mean": 0.40}),
            (2, {"actor/pg_loss": 0.40, "actor/kl_loss": 0.05, "actor/entropy": 0.88, "critic/score/mean": 0.55}),
            (3, {"actor/pg_loss": 1.80, "actor/kl_loss": 0.65, "actor/entropy": 0.12, "critic/score/mean": 0.30}),
            (4, {"actor/pg_loss": 0.36, "actor/kl_loss": 0.04, "actor/entropy": 0.85, "critic/score/mean": 0.68}),
        ]
    elif framework == "openrlhf":
        adapter = build_openrlhf_adapter(
            exp.bridge(),
            optimizer=opt,
            pre_commit_gate=gate,
            collapse_monitor=monitor,
        )
        step_stream = [
            (1, {"policy_loss": 0.45, "kl_mean": 0.02, "entropy_loss": 0.95, "return": 0.40}),
            (2, {"policy_loss": 0.40, "kl_mean": 0.05, "entropy_loss": 0.88, "return": 0.55}),
            (3, {"policy_loss": 1.80, "kl_mean": 0.65, "entropy_loss": 0.12, "return": 0.30}),
            (4, {"policy_loss": 0.36, "kl_mean": 0.04, "entropy_loss": 0.85, "return": 0.68}),
        ]
    elif framework == "torchtune":
        adapter = build_torchtune_adapter(exp.bridge(), optimizer=opt, pre_commit_gate=gate)
        step_stream = [
            (1, {"loss": 0.65, "kl_loss": 0.02, "reward": 0.40, "tokens_per_second_per_gpu": 3100.0}),
            (2, {"loss": 0.60, "kl_loss": 0.05, "reward": 0.55, "tokens_per_second_per_gpu": 3150.0}),
            (3, {"loss": 2.10, "kl_loss": 0.65, "reward": 0.30, "tokens_per_second_per_gpu": 3080.0}),
            (4, {"loss": 0.54, "kl_loss": 0.04, "reward": 0.68, "tokens_per_second_per_gpu": 3200.0}),
        ]
    elif framework == "trl":
        adapter = build_trl_callback(exp.bridge(), optimizer=opt, pre_commit_gate=gate)
        step_stream = [
            (1, {"loss": 0.65, "kl": 0.02, "reward": 0.40, "rewards/margins": 0.05}),
            (2, {"loss": 0.60, "kl": 0.05, "reward": 0.55, "rewards/margins": 0.11}),
            (3, {"loss": 2.10, "kl": 0.65, "reward": 0.30, "rewards/margins": -0.10}),
            (4, {"loss": 0.54, "kl": 0.04, "reward": 0.68, "rewards/margins": 0.18}),
        ]
    else:
        raise ValueError(f"Unsupported framework: {framework!r}")

    lr_trace: list[float] = []
    rejected_steps: list[int] = []
    for step, raw in step_stream:
        if framework == "verl":
            dec = adapter.evaluate_pre_commit(raw, step=step)
            adapter.report_verl_step(raw, step=step)
        elif framework == "openrlhf":
            dec = adapter.evaluate_pre_commit(raw, step=step)
            adapter.report_openrlhf_step(raw, step=step)
        elif framework == "torchtune":
            dec = adapter.evaluate_pre_commit(raw, step=step)
            adapter.report_recipe_step(raw, step=step)
        else:
            state = SimpleNamespace(global_step=step)
            control = SimpleNamespace(should_training_stop=False)
            adapter.on_log(None, state, control, logs=raw)
            dec = adapter.last_pre_commit

        if dec is not None and not dec.commit:
            rejected_steps.append(step)
        lr_now = float(opt.param_groups[0]["lr"])
        lr_trace.append(lr_now)
        kl_val = float(raw.get("actor/kl_loss", raw.get("kl_mean", raw.get("kl_loss", raw.get("kl", 0.0)))))
        recorder.record(step=step, learning_rate=lr_now, metrics={"kl": kl_val}, decision=dec)

    if hasattr(adapter, "finish"):
        adapter.finish()
    else:
        adapter.on_train_end(None, SimpleNamespace(global_step=4), SimpleNamespace(should_training_stop=False))

    replay = FlightReplayer().replay(
        flight_path,
        candidate_policy=PreCommitGatePolicy(max_kl=0.04, kl_metric="kl"),
    )
    return {
        "framework": framework,
        "initial_lr": initial_lr,
        "final_lr": lr_trace[-1],
        "lr_trace": lr_trace,
        "pre_commit_rejected_steps": rejected_steps,
        "what_if_stricter_policy_first_reject_step": replay.candidate_first_reject_step,
        "what_if_lead_steps": replay.lead_steps,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="WeTrain 4-Framework RL Control-Plane Demo")
    parser.add_argument(
        "--framework",
        choices=("verl", "trl", "openrlhf", "torchtune", "all"),
        default="all",
    )
    args = parser.parse_args()
    targets = ["verl", "trl", "openrlhf", "torchtune"] if args.framework == "all" else [args.framework]

    with tempfile.TemporaryDirectory(prefix="wetrain_fw_demo_") as tmp:
        results = [run_framework_demo(fw, Path(tmp)) for fw in targets]
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
