#!/usr/bin/env python3
"""Matched A/B Causal Verification: Bare PyTRIO vs PyTRIO + WeTrain Control Plane.

Runs two arms under identical model (``Qwen/Qwen3.5-4B`` LoRA), identical
preference pairs, identical step budget, and identical initial aggressive LR
(default ``2e-4``) to causally test whether WeTrain's ``KLDivergenceGuard`` +
``PlateauLRDecayAgent`` + ``InterventionPolicy`` prevents KL drift and improves
stability over an unguarded PyTRIO baseline:

- **Arm A (``baseline_bare_pytrio``)**: fixed initial LR, no guards/interventions.
- **Arm B (``wetrain_kl_governed``)**: ``PyTRIOControlAdapter`` +
  ``KLDivergenceGuard(max_kl=0.10, metric="dpo/kl_penalty")`` +
  ``PlateauLRDecayAgent(metric="dpo/loss", patience=2)`` +
  ``InterventionPolicy.learning_rate(...)``.

Both arms log to the same SwanLab project (default ``wetrain-pytrio-ab``) for
side-by-side curve comparison.

Usage:
    PYTRIO_API_KEY=... SWANLAB_API_KEY=... PYTHONPATH=src \
      python examples/pytrio_dpo/ab_compare_wetrain_dpo.py \
      --base-model Qwen/Qwen3.5-4B --steps 6 --batch-pairs 2 \
      --learning-rate 2e-4 --max-kl 0.10 --swanlab-mode cloud
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytrio as trio

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from pytrio_dpo.train_dpo_custom import (  # noqa: E402
    BUILTIN_PREFERENCE_PAIRS,
    _encode_dpo_example,
    make_preference_loss_fn,
)

from wetrain import (  # noqa: E402
    Experiment,
    InterventionPolicy,
    KLDivergenceGuard,
    PlateauLRDecayAgent,
)
from wetrain.integrations import build_pytrio_adapter  # noqa: E402

trio.configure(request_timeout_seconds=600, actor_event_polling_timeout_seconds=600)


@dataclass
class ABConfig:
    base_model: str
    lora_rank: int
    steps: int
    batch_pairs: int
    learning_rate: float
    min_lr: float
    dpo_beta: float
    kl_coef: float
    max_kl: float
    grad_clip_norm: float
    artifact_dir: Path
    swanlab_mode: str
    swanlab_project: str
    arm: str


def _run_arm(
    config: ABConfig,
    *,
    arm_name: str,
    enable_wetrain: bool,
    enable_rollback: bool = False,
) -> dict[str, Any]:
    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config.base_model,
        rank=config.lora_rank,
    )
    reference_client = training_client.save_weights_and_get_sampling_client()
    tokenizer = training_client.get_tokenizer()

    adapter = None
    if enable_wetrain:
        exp = (
            Experiment(arm_name, artifact_dir=config.artifact_dir, enable_checkpoints=False)
            .model(config.base_model, lora_rank=config.lora_rank)
            .optimizer("adamw", learning_rate=config.learning_rate)
            .goal(primary_metric="dpo/loss", direction="min", target=0.0, max_steps=config.steps)
            .interventions(
                InterventionPolicy.learning_rate(
                    max_calls=max(8, config.steps * 2),
                    cooldown_steps=0,
                    min_lr=config.min_lr,
                    max_lr=config.learning_rate * 2.0,
                )
            )
            .agent(
                KLDivergenceGuard(
                    max_kl=config.max_kl,
                    metric="dpo/kl_penalty",
                    reduce_factor=0.5,
                    min_lr=config.min_lr,
                    cooldown_steps=0,
                )
            )
            .agent(
                PlateauLRDecayAgent(
                    metric="dpo/loss",
                    patience=2,
                    factor=0.5,
                    min_lr=config.min_lr,
                    cooldown_steps=1,
                )
            )
        )
        adapter = build_pytrio_adapter(
            exp.bridge(),
            learning_rate=config.learning_rate,
            grad_clip_norm=config.grad_clip_norm,
        )

    swanlab_run = None
    swanlab_url: str | None = None
    if config.swanlab_mode != "disabled":
        import swanlab

        swanlab_run = swanlab.init(
            project=config.swanlab_project,
            experiment_name=arm_name,
            mode=config.swanlab_mode,
            config={
                "arm": arm_name,
                "enable_wetrain": enable_wetrain,
                "base_model": config.base_model,
                "lora_rank": config.lora_rank,
                "steps": config.steps,
                "batch_pairs": config.batch_pairs,
                "initial_lr": config.learning_rate,
                "dpo_beta": config.dpo_beta,
                "kl_coef": config.kl_coef,
                "max_kl_guard": config.max_kl if enable_wetrain else None,
            },
        )
        if adapter is not None:
            swanlab_url = adapter.attach_swanlab_run(swanlab_run)
        else:
            swanlab_url = getattr(swanlab_run, "url", None) or getattr(
                getattr(getattr(swanlab_run, "public", None), "cloud", None), "experiment_url", None
            )
        if swanlab_url:
            print(f"[{arm_name}] SwanLab URL: {swanlab_url}")

    # Pre-encode fixed pairs & precompute ref logprobs once for this arm.
    history: list[dict[str, Any]] = []
    consumed_lrs: list[float] = []
    last_safe_remote_path: str | None = None
    rollback_count = 0
    try:
        for step in range(1, config.steps + 1):
            t0 = time.perf_counter()
            start = (step - 1) * config.batch_pairs
            batch_pairs = [
                BUILTIN_PREFERENCE_PAIRS[(start + i) % len(BUILTIN_PREFERENCE_PAIRS)]
                for i in range(config.batch_pairs)
            ]
            datums: list[Any] = []
            masks: list[np.ndarray] = []
            for pair in batch_pairs:
                c_d, c_m = _encode_dpo_example(tokenizer, trio, prompt=pair["prompt"], response=pair["chosen"])
                r_d, r_m = _encode_dpo_example(tokenizer, trio, prompt=pair["prompt"], response=pair["rejected"])
                datums.extend([c_d, r_d])
                masks.extend([c_m, r_m])

            ref_futs = [
                reference_client.compute_logprobs(
                    trio.ModelInput.from_ints(d.model_input.to_ints() + [int(d.loss_fn_inputs["target_tokens"].data[-1])])
                )
                for d in datums
            ]
            ref_lps = [[float(v) for v in f.result()[1:]] for f in ref_futs]
            loss_fn = make_preference_loss_fn(
                objective="ln_kl_dpo",
                reference_logprobs=ref_lps,
                response_masks=masks,
                dpo_beta=config.dpo_beta,
                kl_coef=config.kl_coef,
            )

            adam_params = (
                adapter.current_adam_params()
                if adapter is not None
                else trio.AdamParams(learning_rate=config.learning_rate, grad_clip_norm=config.grad_clip_norm)
            )
            lr_now = float(adam_params.learning_rate)
            consumed_lrs.append(lr_now)

            fwdbwd_res = training_client.forward_backward_custom(datums, loss_fn).result()
            metrics = dict(getattr(fwdbwd_res, "metrics", {}) or {})
            kl_now = float(metrics.get("dpo/kl_penalty", 0.0))
            rolled_back = False

            if enable_rollback and kl_now > config.max_kl and last_safe_remote_path is not None:
                # PyTRIO disallows calling load_state() in-place after training has started;
                # spawn a fresh TrainingClient from the last healthy checkpoint instead.
                optim_res = None
                training_client = service_client.create_training_client_from_state_with_optimizer(
                    last_safe_remote_path
                )
                rollback_count += 1
                rolled_back = True
                print(
                    f"  [{arm_name} step {step}] KL spike ({kl_now:.4f} > {config.max_kl}) -> "
                    f"skipped optim_step & rolled back via create_training_client_from_state_with_optimizer({last_safe_remote_path})"
                )
            else:
                optim_res = training_client.optim_step(adam_params).result()
                if enable_rollback and kl_now <= config.max_kl:
                    save_res = training_client.save_state(name=f"{arm_name}-safe-step-{step}").result()
                    last_safe_remote_path = getattr(save_res, "path", None)

            should_stop = False
            next_lr = lr_now
            if adapter is not None:
                step_res = adapter.report_pytrio_step(fwdbwd_res, optim_res, step=step)
                should_stop = step_res.should_stop
                next_lr = adapter.adam_params.learning_rate

            elapsed = time.perf_counter() - t0
            history.append(
                {
                    "step": step,
                    "consumed_lr": lr_now,
                    "next_lr": next_lr,
                    "rolled_back": rolled_back,
                    "dpo_loss": round(float(metrics.get("dpo/loss", float("nan"))), 5),
                    "ln_dpo_loss": round(float(metrics.get("dpo/ln_dpo_loss", float("nan"))), 5),
                    "kl_penalty": round(kl_now, 5),
                    "accuracy": round(float(metrics.get("dpo/accuracy", float("nan"))), 4),
                    "margin": round(float(metrics.get("dpo/margin", float("nan"))), 5),
                    "step_seconds": round(elapsed, 2),
                }
            )
            if swanlab_run is not None:
                import swanlab

                swanlab.log(
                    {
                        **metrics,
                        "control/consumed_lr": lr_now,
                        "control/next_lr": next_lr,
                        "control/rollback_count": rollback_count,
                        "time/step_seconds": elapsed,
                    },
                    step=step,
                )

            print(
                f"[{arm_name} step {step}/{config.steps}] "
                f"loss={metrics.get('dpo/loss', float('nan')):.4f} "
                f"ln_dpo={metrics.get('dpo/ln_dpo_loss', float('nan')):.4f} "
                f"kl={kl_now:.4f} "
                f"margin={metrics.get('dpo/margin', float('nan')):+.4f} "
                f"lr={lr_now:.2e}->{next_lr:.2e} rb={rolled_back} | {elapsed:.1f}s"
            )
            if should_stop:
                break

        interventions = dict(adapter.bridge.intervention_tracker.counts) if adapter is not None else {}
        if adapter is not None:
            adapter.finish()

        losses = [h["dpo_loss"] for h in history]
        kls = [h["kl_penalty"] for h in history]
        return {
            "arm": arm_name,
            "enable_wetrain": enable_wetrain,
            "enable_rollback": enable_rollback,
            "rollback_count": rollback_count,
            "swanlab_url": str(swanlab_url) if swanlab_url else None,
            "interventions": interventions,
            "consumed_lrs": consumed_lrs,
            "final_dpo_loss": losses[-1],
            "best_dpo_loss": min(losses),
            "max_kl_penalty": max(kls),
            "final_kl_penalty": kls[-1],
            "final_margin": history[-1]["margin"],
            "history": history,
        }
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()


def parse_args() -> ABConfig:
    parser = argparse.ArgumentParser(description="Matched A/B: Bare PyTRIO vs PyTRIO + WeTrain KL Guard")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--batch-pairs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--max-kl", type=float, default=0.10)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--artifact-dir", type=Path, default=Path(".wetrain_pytrio_ab"))
    parser.add_argument("--swanlab-mode", choices=("cloud", "local", "disabled"), default="cloud")
    parser.add_argument("--swanlab-project", default="wetrain-pytrio-ab")
    parser.add_argument("--arm", choices=("all", "baseline", "governed", "rollback"), default="all")
    args = parser.parse_args()
    return ABConfig(
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        steps=args.steps,
        batch_pairs=args.batch_pairs,
        learning_rate=args.learning_rate,
        min_lr=args.min_lr,
        dpo_beta=args.dpo_beta,
        kl_coef=args.kl_coef,
        max_kl=args.max_kl,
        grad_clip_norm=args.grad_clip_norm,
        artifact_dir=args.artifact_dir,
        swanlab_mode=args.swanlab_mode,
        swanlab_project=args.swanlab_project,
        arm=args.arm,
    )


def main() -> int:
    config = parse_args()
    arms: dict[str, Any] = {}
    if config.arm in {"all", "baseline"}:
        arms["baseline_bare_pytrio"] = _run_arm(
            config, arm_name="baseline-bare-pytrio", enable_wetrain=False, enable_rollback=False
        )
    if config.arm in {"all", "governed"}:
        arms["wetrain_kl_governed"] = _run_arm(
            config, arm_name="wetrain-kl-governed", enable_wetrain=True, enable_rollback=False
        )
    if config.arm in {"all", "rollback"}:
        arms["wetrain_kl_guard_rollback"] = _run_arm(
            config, arm_name="wetrain-kl-guard-rollback", enable_wetrain=True, enable_rollback=True
        )
    comparison = {
        "base_model": config.base_model,
        "initial_lr": config.learning_rate,
        "max_kl_guard": config.max_kl,
        "arms": arms,
    }
    print(json.dumps(comparison, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
