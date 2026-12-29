#!/usr/bin/env python3
"""Live PyTRIO verification of Pre-Commit Gate + Ping-Pong Safe Anchor on Qwen/Qwen3.5-4B.

Demonstrates zero-pollution protection under an aggressive initial LR (``2e-4``):
1. Saves an initial safe anchor at step 0 *before* any aggressive update.
2. On every step, evaluates ``adapter.evaluate_pre_commit(fwdbwd_res, step=step)``
   *before* calling ``optim_step``:
   - If ``kl > max_kl``: skips ``optim_step``, rolls back to the pre-update
     Ping-Pong safe anchor via ``create_training_client_from_state_with_optimizer``,
     and lets ``KLDivergenceGuard`` halve the LR for the next attempt.
   - If healthy: saves pre-update anchor on schedule, then commits ``optim_step``.

Logs directly to SwanLab project ``wetrain-pytrio-ab`` alongside the unguarded
baseline (``baseline-bare-pytrio``) and LR-only arm (``wetrain-kl-governed``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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

from wetrain import Experiment, InterventionPolicy, KLDivergenceGuard  # noqa: E402
from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy  # noqa: E402
from wetrain.integrations import build_pytrio_adapter  # noqa: E402

trio.configure(request_timeout_seconds=600, actor_event_polling_timeout_seconds=600)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Pre-Commit Gate + Ping-Pong Anchor verification on PyTRIO")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--batch-pairs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--max-kl", type=float, default=0.10)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--artifact-dir", type=Path, default=Path("/tmp/wetrain_pre_commit_live"))
    parser.add_argument("--swanlab-mode", choices=("cloud", "local", "disabled"), default="cloud")
    parser.add_argument("--swanlab-project", default="wetrain-pytrio-ab")
    parser.add_argument("--swanlab-experiment-name", default="wetrain-precommit-pingpong-v2")
    args = parser.parse_args()

    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(base_model=args.base_model, rank=args.lora_rank)
    reference_client = training_client.save_weights_and_get_sampling_client()
    tokenizer = training_client.get_tokenizer()

    gate = PreCommitGate(
        PreCommitGatePolicy(
            max_kl=args.max_kl,
            kl_metric="dpo/kl_penalty",
            max_loss_ratio=4.0,
            loss_metric="dpo/loss",
            anchor_interval_steps=1,
            rollback_after_consecutive_rejects=1,
        )
    )
    # Save initial step-0 healthy anchor BEFORE any aggressive LR step.
    init_save = training_client.save_state(name=f"{args.swanlab_experiment_name}-anchor-step-0").result()
    gate.record_anchor(step=0, path=str(init_save.path))

    exp = (
        Experiment(args.swanlab_experiment_name, artifact_dir=args.artifact_dir, enable_checkpoints=False)
        .model(args.base_model, lora_rank=args.lora_rank)
        .optimizer("adamw", learning_rate=args.learning_rate)
        .goal(primary_metric="dpo/loss", direction="min", target=0.0, max_steps=args.steps)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=max(10, args.steps * 2),
                cooldown_steps=0,
                min_lr=args.min_lr,
                max_lr=args.learning_rate * 2.0,
            )
        )
        .agent(
            KLDivergenceGuard(
                max_kl=args.max_kl,
                metric="dpo/kl_penalty",
                reduce_factor=0.5,
                min_lr=args.min_lr,
                cooldown_steps=0,
            )
        )
    )
    adapter = build_pytrio_adapter(
        exp.bridge(),
        learning_rate=args.learning_rate,
        grad_clip_norm=1.0,
        pre_commit_gate=gate,
    )

    swanlab_run = None
    swanlab_url: str | None = None
    if args.swanlab_mode != "disabled":
        import swanlab

        swanlab_run = swanlab.init(
            project=args.swanlab_project,
            experiment_name=args.swanlab_experiment_name,
            mode=args.swanlab_mode,
            config={
                "arm": args.swanlab_experiment_name,
                "base_model": args.base_model,
                "initial_lr": args.learning_rate,
                "max_kl": args.max_kl,
                "pre_commit_gate": True,
                "ping_pong_anchor": True,
            },
        )
        swanlab_url = adapter.attach_swanlab_run(swanlab_run)
        if swanlab_url:
            print(f"[pre-commit-live] SwanLab URL: {swanlab_url}")

    history: list[dict[str, Any]] = []
    try:
        for step in range(1, args.steps + 1):
            t0 = time.perf_counter()
            start = (step - 1) * args.batch_pairs
            batch_pairs = [
                BUILTIN_PREFERENCE_PAIRS[(start + i) % len(BUILTIN_PREFERENCE_PAIRS)]
                for i in range(args.batch_pairs)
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
                dpo_beta=args.dpo_beta,
                kl_coef=args.kl_coef,
            )

            adam_params = adapter.current_adam_params()
            lr_now = float(adam_params.learning_rate)
            fwdbwd_res = training_client.forward_backward_custom(datums, loss_fn).result()
            decision = adapter.evaluate_pre_commit(fwdbwd_res, step=step)

            optim_res: Any = None
            if decision.commit:
                # Save pre-update healthy anchor BEFORE applying optim_step so rollback always lands on clean weights!
                if decision.should_save_anchor:
                    anchor_res = training_client.save_state(
                        name=f"{args.swanlab_experiment_name}-pre-step-{step}"
                    ).result()
                    gate.record_anchor(step=step - 1, path=str(anchor_res.path))
                optim_res = training_client.optim_step(adam_params).result()
            elif decision.should_rollback and decision.safe_anchor_path is not None:
                # Roll back to pre-update healthy anchor (never committing the bad step!).
                training_client = service_client.create_training_client_from_state_with_optimizer(
                    decision.safe_anchor_path
                )

            step_res = adapter.report_pytrio_step(fwdbwd_res, optim_res, step=step)
            next_lr = adapter.adam_params.learning_rate
            elapsed = time.perf_counter() - t0
            metrics = dict(getattr(fwdbwd_res, "metrics", {}) or {})

            rec = {
                "step": step,
                "committed": decision.commit,
                "rolled_back": decision.should_rollback,
                "reason": decision.reason,
                "consumed_lr": lr_now,
                "next_lr": next_lr,
                "dpo_loss": round(float(metrics.get("dpo/loss", float("nan"))), 5),
                "ln_dpo_loss": round(float(metrics.get("dpo/ln_dpo_loss", float("nan"))), 5),
                "kl_penalty": round(float(metrics.get("dpo/kl_penalty", float("nan"))), 5),
                "margin": round(float(metrics.get("dpo/margin", float("nan"))), 5),
                "step_seconds": round(elapsed, 2),
            }
            history.append(rec)
            if swanlab_run is not None:
                import swanlab

                swanlab.log(
                    {
                        **metrics,
                        "control/consumed_lr": lr_now,
                        "control/next_lr": next_lr,
                        "control/committed": int(decision.commit),
                        "control/rolled_back": int(decision.should_rollback),
                        "time/step_seconds": elapsed,
                    },
                    step=step,
                )
            print(
                f"[pre-commit step {step}/{args.steps}] commit={decision.commit} rb={decision.should_rollback} "
                f"loss={rec['dpo_loss']:.4f} ln_dpo={rec['ln_dpo_loss']:.4f} kl={rec['kl_penalty']:.4f} "
                f"margin={rec['margin']:+.4f} lr={lr_now:.2e}->{next_lr:.2e} | {elapsed:.1f}s"
            )
            if step_res.should_stop:
                break

        adapter.finish()
        print(
            json.dumps(
                {
                    "swanlab_url": swanlab_url,
                    "gate_stats": gate.stats(),
                    "interventions": dict(adapter.bridge.intervention_tracker.counts),
                    "history": history,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()


if __name__ == "__main__":
    raise SystemExit(main())
