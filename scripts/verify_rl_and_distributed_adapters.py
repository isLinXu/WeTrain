#!/usr/bin/env python3
"""Batch end-to-end verification matrix for all 17 RL, distributed & multimodal adapters.

Verifies ``verl``, ``trl``, ``openrlhf``, ``torchtune``, ``megatron``,
``torchtitan``, ``deepspeed``, ``mlx_lm``, ``diffusers``, ``lerobot``,
``areal``, ``axolotl``, ``accelerate``, ``ray_train``, ``slime``,
``tunix``, and ``twinkle`` across four invariants without requiring external GPU clusters:

1. Observe-only zero side effects (``apply_learning_rate=False``).
2. ``PreCommitGate`` spike rejection before optimizer step + Ping-Pong anchor ref.
3. Governed LR reduction within ``InterventionPolicy`` bounds and ``max_calls`` cap.
4. ``FlightRecorder`` recording + zero-GPU ``FlightReplayer`` What-If HTML/SVG export.

Run::

    PYTHONPATH=src python scripts/verify_rl_and_distributed_adapters.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from typing import Any

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import (
    ControlPlaneCertifier,
    FlightRecorder,
    FlightReplayer,
    PreCommitGate,
    PreCommitGatePolicy,
)
from wetrain.integrations import (
    build_accelerate_adapter,
    build_areal_adapter,
    build_axolotl_callback,
    build_deepspeed_adapter,
    build_diffusers_adapter,
    build_lerobot_adapter,
    build_megatron_adapter,
    build_mlx_lm_adapter,
    build_openrlhf_adapter,
    build_ray_train_adapter,
    build_slime_adapter,
    build_torchtitan_adapter,
    build_torchtune_adapter,
    build_trl_callback,
    build_tunix_adapter,
    build_twinkle_adapter,
    build_verl_adapter,
)


class _SimOptimizer:
    def __init__(self, lr: float) -> None:
        self.param_groups = [{"lr": float(lr)}]


FRAMEWORK_SPECS: list[dict[str, Any]] = [
    {
        "name": "verl",
        "kind": "rl",
        "guard_metric": "kl",
        "threshold": 0.10,
        "healthy": {"actor/pg_loss": 0.42, "actor/kl_loss": 0.02, "critic/score/mean": 0.55},
        "warn": {"actor/pg_loss": 0.50, "actor/kl_loss": 0.06, "critic/score/mean": 0.60},
        "spike": {"actor/pg_loss": 2.40, "actor/kl_loss": 0.85, "critic/score/mean": 0.20},
    },
    {
        "name": "trl",
        "kind": "rl",
        "guard_metric": "kl",
        "threshold": 0.10,
        "healthy": {"loss": 0.62, "kl": 0.02, "reward": 0.55, "rewards/margins": 0.10},
        "warn": {"loss": 0.58, "kl": 0.06, "reward": 0.60, "rewards/margins": 0.12},
        "spike": {"loss": 2.80, "kl": 0.85, "reward": 0.20, "rewards/margins": -0.15},
    },
    {
        "name": "openrlhf",
        "kind": "rl",
        "guard_metric": "kl",
        "threshold": 0.10,
        "healthy": {"policy_loss": 0.40, "kl_mean": 0.02, "return": 0.55},
        "warn": {"policy_loss": 0.45, "kl_mean": 0.06, "return": 0.60},
        "spike": {"policy_loss": 2.50, "kl_mean": 0.85, "return": 0.20},
    },
    {
        "name": "torchtune",
        "kind": "rl",
        "guard_metric": "kl",
        "threshold": 0.10,
        "healthy": {"loss": 0.60, "kl_loss": 0.02, "reward": 0.55},
        "warn": {"loss": 0.56, "kl_loss": 0.06, "reward": 0.60},
        "spike": {"loss": 2.70, "kl_loss": 0.85, "reward": 0.20},
    },
    {
        "name": "megatron",
        "kind": "distributed",
        "guard_metric": "grad_norm",
        "threshold": 5.0,
        "healthy": {"lm loss": 2.40, "grad-norm": 0.9, "throughput per GPU (TFLOP/s/GPU)": 145.0},
        "warn": {"lm loss": 2.35, "grad-norm": 3.5, "throughput per GPU (TFLOP/s/GPU)": 146.0},
        "spike": {"lm loss": 18.0, "grad-norm": 42.0, "throughput per GPU (TFLOP/s/GPU)": 140.0},
    },
    {
        "name": "torchtitan",
        "kind": "distributed",
        "guard_metric": "grad_norm",
        "threshold": 5.0,
        "healthy": {"loss_metrics/global_avg_loss": 2.30, "grad_norm": 0.8, "throughput/mfu": 0.48},
        "warn": {"loss_metrics/global_avg_loss": 2.25, "grad_norm": 3.2, "throughput/mfu": 0.48},
        "spike": {"loss_metrics/global_avg_loss": 16.0, "grad_norm": 38.0, "throughput/mfu": 0.45},
    },
    {
        "name": "deepspeed",
        "kind": "distributed",
        "guard_metric": "grad_norm",
        "threshold": 5.0,
        "healthy": {"train_loss": 2.10, "global_grad_norm": 0.7, "samples_per_sec": 64.0},
        "warn": {"train_loss": 2.05, "global_grad_norm": 3.1, "samples_per_sec": 64.0},
        "spike": {"train_loss": 15.0, "global_grad_norm": 32.0, "samples_per_sec": 60.0},
    },
    {
        "name": "mlx_lm",
        "kind": "distributed",
        "guard_metric": "grad_norm",
        "threshold": 5.0,
        "healthy": {"train_loss": 1.85, "grad_norm": 0.8, "tokens_per_sec": 920.0},
        "warn": {"train_loss": 1.80, "grad_norm": 3.0, "tokens_per_sec": 930.0},
        "spike": {"train_loss": 14.0, "grad_norm": 36.0, "tokens_per_sec": 900.0},
    },
    {
        "name": "diffusers",
        "kind": "distributed",
        "guard_metric": "grad_norm",
        "threshold": 5.0,
        "healthy": {"flow_matching_loss": 0.35, "grad_norm": 0.7, "eval/clip_score": 0.32},
        "warn": {"flow_matching_loss": 0.33, "grad_norm": 3.1, "eval/clip_score": 0.33},
        "spike": {"flow_matching_loss": 6.50, "grad_norm": 34.0, "eval/clip_score": 0.12},
    },
    {
        "name": "lerobot",
        "kind": "distributed",
        "guard_metric": "grad_norm",
        "threshold": 5.0,
        "healthy": {"l1_loss": 0.22, "grad_norm": 0.6, "eval/pc_success": 68.0},
        "warn": {"l1_loss": 0.20, "grad_norm": 3.2, "eval/pc_success": 70.0},
        "spike": {"l1_loss": 5.20, "grad_norm": 39.0, "eval/pc_success": 12.0},
    },
    {
        "name": "areal",
        "kind": "rl",
        "guard_metric": "kl",
        "threshold": 0.10,
        "healthy": {"actor/loss": 0.45, "actor/kl": 0.02, "rollout/reward_mean": 0.55, "staleness/mean": 1.1},
        "warn": {"actor/loss": 0.48, "actor/kl": 0.06, "rollout/reward_mean": 0.58, "staleness/mean": 2.4},
        "spike": {"actor/loss": 2.60, "actor/kl": 0.85, "rollout/reward_mean": 0.18, "staleness/mean": 8.5},
    },
    {
        "name": "axolotl",
        "kind": "rl",
        "guard_metric": "kl",
        "threshold": 0.10,
        "healthy": {"loss": 0.58, "kl": 0.02, "reward": 0.54},
        "warn": {"loss": 0.55, "kl": 0.06, "reward": 0.58},
        "spike": {"loss": 2.75, "kl": 0.85, "reward": 0.19},
    },
    {
        "name": "accelerate",
        "kind": "distributed",
        "guard_metric": "grad_norm",
        "threshold": 5.0,
        "healthy": {"train_loss": 1.90, "grad_norm": 0.8},
        "warn": {"train_loss": 1.85, "grad_norm": 3.1},
        "spike": {"train_loss": 14.5, "grad_norm": 38.0},
    },
    {
        "name": "ray_train",
        "kind": "distributed",
        "guard_metric": "grad_norm",
        "threshold": 5.0,
        "healthy": {"train_loss": 2.00, "grad_norm": 0.7},
        "warn": {"train_loss": 1.95, "grad_norm": 3.0},
        "spike": {"train_loss": 13.5, "grad_norm": 35.0},
    },
    {
        "name": "slime",
        "kind": "rl",
        "guard_metric": "kl",
        "threshold": 0.10,
        "healthy": {"train/pg_loss": 0.42, "train/kl_loss": 0.02, "rollout/reward_mean": 0.56},
        "warn": {"train/pg_loss": 0.46, "train/kl_loss": 0.06, "rollout/reward_mean": 0.59},
        "spike": {"train/pg_loss": 2.50, "train/kl_loss": 0.85, "rollout/reward_mean": 0.15},
    },
    {
        "name": "tunix",
        "kind": "rl",
        "guard_metric": "kl",
        "threshold": 0.10,
        "healthy": {"grpo/loss": 0.48, "grpo/kl": 0.02, "grpo/reward_mean": 0.54},
        "warn": {"grpo/loss": 0.51, "grpo/kl": 0.06, "grpo/reward_mean": 0.58},
        "spike": {"grpo/loss": 2.65, "grpo/kl": 0.85, "grpo/reward_mean": 0.16},
    },
    {
        "name": "twinkle",
        "kind": "rl",
        "guard_metric": "kl",
        "threshold": 0.10,
        "healthy": {"loss:mean": 0.55, "kl:mean": 0.02, "reward:mean": 0.56},
        "warn": {"loss:mean": 0.58, "kl:mean": 0.06, "reward:mean": 0.60},
        "spike": {"loss:mean": 14.0, "kl:mean": 0.85, "reward:mean": 0.14},
    },
]


def _make_adapter(
    name: str,
    bridge: Any,
    *,
    opt: _SimOptimizer,
    apply_lr: bool,
    gate: PreCommitGate | None = None,
) -> tuple[Any, list[_SimOptimizer]]:
    if name == "verl":
        return build_verl_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "trl":
        return build_trl_callback(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "openrlhf":
        return build_openrlhf_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "torchtune":
        return build_torchtune_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "megatron":
        return build_megatron_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "torchtitan":
        opt2 = _SimOptimizer(lr=opt.param_groups[0]["lr"])
        container = SimpleNamespace(optimizers=[opt, opt2])
        return (
            build_torchtitan_adapter(
                bridge,
                optimizers_container=container,
                apply_learning_rate=apply_lr,
                pre_commit_gate=gate,
            ),
            [opt, opt2],
        )
    if name == "deepspeed":
        engine = SimpleNamespace(optimizer=opt)
        return build_deepspeed_adapter(bridge, engine=engine, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "mlx_lm":
        return build_mlx_lm_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "diffusers":
        return build_diffusers_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "lerobot":
        return build_lerobot_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "areal":
        return build_areal_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "axolotl":
        return build_axolotl_callback(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "accelerate":
        return build_accelerate_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "ray_train":
        return build_ray_train_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "slime":
        return build_slime_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "tunix":
        return build_tunix_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    if name == "twinkle":
        return build_twinkle_adapter(bridge, optimizer=opt, apply_learning_rate=apply_lr, pre_commit_gate=gate), [opt]
    raise ValueError(f"Unknown framework: {name!r}")


def _step_adapter(name: str, adapter: Any, raw: dict[str, float], step: int) -> Any:
    if name == "verl":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_verl_step(raw, step=step)
        return dec
    if name == "trl":
        state = SimpleNamespace(global_step=step)
        control = SimpleNamespace(should_training_stop=False)
        adapter.on_log(None, state, control, logs=raw)
        return adapter.last_pre_commit
    if name == "openrlhf":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_openrlhf_step(raw, step=step)
        return dec
    if name == "torchtune":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_recipe_step(raw, step=step)
        return dec
    if name == "megatron":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_megatron_iteration(raw, iteration=step)
        return dec
    if name == "torchtitan":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_torchtitan_step(raw, step=step)
        return dec
    if name == "deepspeed":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_deepspeed_step(raw, step=step)
        return dec
    if name == "mlx_lm":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_mlx_step(raw, step=step)
        return dec
    if name == "diffusers":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_diffusers_step(raw, step=step)
        return dec
    if name == "lerobot":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_lerobot_step(raw, step=step)
        return dec
    if name == "areal":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_areal_step(raw, step=step)
        return dec
    if name == "axolotl":
        state = SimpleNamespace(global_step=step)
        control = SimpleNamespace(should_training_stop=False)
        adapter.on_log(None, state, control, logs=raw)
        return adapter.last_pre_commit
    if name == "accelerate":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_accelerate_step(raw, step=step)
        return dec
    if name == "ray_train":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_ray_step(raw, step=step)
        return dec
    if name == "slime":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_slime_step(raw, step=step)
        return dec
    if name == "tunix":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_tunix_step(raw, step=step)
        return dec
    if name == "twinkle":
        dec = adapter.evaluate_pre_commit(raw, step=step)
        adapter.report_twinkle_step(raw, step=step)
        return dec
    raise ValueError(f"Unknown framework: {name!r}")


def verify_one(spec: dict[str, Any], root: Path) -> dict[str, Any]:
    t0 = perf_counter()
    name = spec["name"]
    guard_metric = spec["guard_metric"]
    threshold = float(spec["threshold"])
    goal_metric = "reward" if spec["kind"] == "rl" else "loss"
    goal_dir = "max" if spec["kind"] == "rl" else "min"
    goal_target = 1.0 if spec["kind"] == "rl" else 0.0

    # 1. Observe-only check
    opt_obs = _SimOptimizer(lr=1e-4)
    exp_obs = (
        Experiment(f"batch-obs-{name}", artifact_dir=root / f"obs_{name}", enable_checkpoints=False)
        .model("sim")
        .optimizer("adamw", learning_rate=1e-4)
        .goal(primary_metric=goal_metric, direction=goal_dir, target=goal_target, max_steps=10)
    )
    ad_obs, obs_opts = _make_adapter(name, exp_obs.bridge(), opt=opt_obs, apply_lr=False)
    for s, raw in ((1, spec["healthy"]), (2, spec["spike"])):
        _step_adapter(name, ad_obs, raw, s)
    observe_ok = all(abs(o.param_groups[0]["lr"] - 1e-4) < 1e-12 for o in obs_opts)
    if hasattr(ad_obs, "finish"):
        ad_obs.finish()

    # 2 & 3 & 4. Governed PreCommitGate + LR budget + FlightRecorder + HTML Replay
    opt_gov = _SimOptimizer(lr=2e-4)
    if guard_metric == "grad_norm":
        gate_policy = PreCommitGatePolicy(max_grad_norm=threshold, grad_norm_metric="grad_norm")
        stricter_policy = PreCommitGatePolicy(max_grad_norm=threshold * 0.5, grad_norm_metric="grad_norm")
    else:
        gate_policy = PreCommitGatePolicy(max_kl=threshold, kl_metric="kl")
        stricter_policy = PreCommitGatePolicy(max_kl=threshold * 0.5, kl_metric="kl")

    gate = PreCommitGate(gate_policy)
    gate.record_anchor(step=0, path=f"{name}://anchor-0")
    exp_gov = (
        Experiment(f"batch-gov-{name}", artifact_dir=root / f"gov_{name}", enable_checkpoints=False)
        .model("sim")
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric=goal_metric, direction=goal_dir, target=goal_target, max_steps=10)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=2,
                cooldown_steps=0,
                min_lr=5e-5,
                max_lr=2e-4,
            )
        )
        .agent(
            KLDivergenceGuard(
                max_kl=threshold,
                metric=guard_metric,
                reduce_factor=0.5,
                min_lr=5e-5,
                cooldown_steps=0,
            )
        )
    )
    ad_gov, gov_opts = _make_adapter(name, exp_gov.bridge(), opt=opt_gov, apply_lr=True, gate=gate)
    flight_path = root / f"{name}.wtflight.jsonl"
    recorder = FlightRecorder(flight_path)

    trace_lrs: list[float] = []
    pre_commit_blocked_step3 = False
    anchor_matched = False
    for s, raw in ((1, spec["healthy"]), (2, spec["warn"]), (3, spec["spike"]), (4, spec["spike"]), (5, spec["spike"])):
        dec = _step_adapter(name, ad_gov, raw, s)
        if s == 3 and dec is not None:
            pre_commit_blocked_step3 = (not dec.commit) and dec.should_rollback
            anchor_matched = dec.safe_anchor_path == f"{name}://anchor-0"
        lr_now = float(gov_opts[0].param_groups[0]["lr"])
        trace_lrs.append(lr_now)
        val = (
            float(raw.get("grad-norm", raw.get("grad_norm", raw.get("global_grad_norm", 0.0))))
            if guard_metric == "grad_norm"
            else float(
                raw.get(
                    "actor/kl_loss",
                    raw.get(
                        "actor/kl",
                        raw.get(
                            "train/kl_loss",
                            raw.get(
                                "grpo/kl",
                                raw.get("kl:mean", raw.get("kl_mean", raw.get("kl_loss", raw.get("kl", 0.0)))),
                            ),
                        ),
                    ),
                )
            )
        )
        recorder.record(step=s, learning_rate=lr_now, metrics={guard_metric: val}, decision=dec)

    if hasattr(ad_gov, "finish"):
        ad_gov.finish()

    # Check multi-optimizer sync (e.g. TorchTitan OptimizersContainer) + budget=2 enforcement (2e-4 -> 1e-4 -> 5e-5 -> 5e-5).
    all_opts_synced = all(abs(o.param_groups[0]["lr"] - 5e-5) < 1e-12 for o in gov_opts)
    lr_budget_ok = (
        abs(trace_lrs[2] - 1e-4) < 1e-12
        and abs(trace_lrs[3] - 5e-5) < 1e-12
        and abs(trace_lrs[4] - 5e-5) < 1e-12
        and all_opts_synced
    )

    replay = FlightReplayer().replay(flight_path, candidate_policy=stricter_policy)
    html_path = replay.export_html(root / f"{name}_replay.html")
    replay_ok = (
        replay.candidate_first_reject_step == 2
        and replay.lead_steps == 1
        and html_path.is_file()
        and "<svg" in html_path.read_text(encoding="utf-8")
    )

    # Also cross-check L4 certification for this framework.
    cert_fn = getattr(ControlPlaneCertifier(), f"certify_{name}")
    cert_rep = cert_fn()
    cert_ok = cert_rep.passed and cert_rep.achieved_level == "L4"

    passed = observe_ok and pre_commit_blocked_step3 and anchor_matched and lr_budget_ok and replay_ok and cert_ok
    return {
        "framework": name,
        "passed": passed,
        "observe_only_ok": observe_ok,
        "pre_commit_ok": pre_commit_blocked_step3 and anchor_matched,
        "lr_budget_ok": lr_budget_ok,
        "replay_html_ok": replay_ok,
        "certified_l4": cert_ok,
        "lr_trace": trace_lrs,
        "duration_ms": round((perf_counter() - t0) * 1000.0, 2),
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="wetrain_batch_verify_") as tmp:
        root = Path(tmp)
        results = [verify_one(spec, root) for spec in FRAMEWORK_SPECS]

    print("| Framework | Observe-Only | PreCommitGate | LR Budget & Sync | What-If Replay HTML | L4 Cert | Time (ms) |")
    print("| --- | :---: | :---: | :---: | :---: | :---: | ---: |")
    for r in results:
        mark = lambda ok: "PASS" if ok else "FAIL"  # noqa: E731
        print(
            f"| `{r['framework']}` | {mark(r['observe_only_ok'])} | {mark(r['pre_commit_ok'])} | "
            f"{mark(r['lr_budget_ok'])} | {mark(r['replay_html_ok'])} | {mark(r['certified_l4'])} | {r['duration_ms']:.2f} |"
        )
    print()
    print(json.dumps({"total": len(results), "passed": sum(1 for r in results if r["passed"])}, indent=2))
    return 0 if all(r["passed"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
