#!/usr/bin/env python3
"""Live PyTRIO verification of Counterfactual Shadow Forking on Qwen/Qwen3.5-4B.

Workflow:
1. Run 1 warm-up LN-KL-DPO step on ``Qwen/Qwen3.5-4B`` (LoRA rank=8) and save a
   shared remote anchor via ``save_state``.
2. Invoke ``ShadowForkOrchestrator.run_async()`` to fork 3 parallel shadow branches
   from that exact anchor (``lr=2e-4`` aggressive, ``lr=5e-5`` balanced,
   ``lr=1e-5`` conservative) and evaluate each for 2 lookahead steps concurrently.
3. Automatically reject any branch violating ``kl_penalty <= 0.15`` and promote the
   highest-margin feasible branch back to the main line (zero-copy handle handoff)
   for a follow-up step, logging all branch comparisons to SwanLab & ExperimentMemory.
"""

from __future__ import annotations

import argparse
import asyncio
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

from wetrain.memory import ExperimentMemory  # noqa: E402
from wetrain.orchestration.shadow_fork import (  # noqa: E402
    ShadowBranchSpec,
    ShadowForkOrchestrator,
)

trio.configure(request_timeout_seconds=600, actor_event_polling_timeout_seconds=600)


def _extract_metrics(res: Any) -> dict[str, float]:
    raw = getattr(res, "metrics", None)
    if isinstance(raw, dict):
        return {str(k): float(v) for k, v in raw.items() if isinstance(v, (int, float))}
    return {}


async def _run_dpo_step_async(
    *,
    client: Any,
    batch_data: list[Any],
    loss_fn: Any,
    lr: float,
) -> dict[str, float]:
    fwd_fut = await client.forward_backward_custom_async(batch_data, loss_fn)
    fwd_res = await fwd_fut
    opt_fut = await client.optim_step_async(trio.AdamParams(learning_rate=lr))
    await opt_fut
    return _extract_metrics(fwd_res)


async def _run_async(args: argparse.Namespace) -> dict[str, Any]:
    service_client = trio.ServiceClient()
    main_client = service_client.create_lora_training_client(
        base_model=args.base_model,
        rank=args.lora_rank,
    )
    reference_client = main_client.save_weights_and_get_sampling_client()
    tokenizer = main_client.get_tokenizer()

    pairs = BUILTIN_PREFERENCE_PAIRS[: args.batch_pairs]
    batch_data: list[Any] = []
    masks: list[np.ndarray] = []
    for pair in pairs:
        c_d, c_m = _encode_dpo_example(tokenizer, trio, prompt=pair["prompt"], response=pair["chosen"])
        r_d, r_m = _encode_dpo_example(tokenizer, trio, prompt=pair["prompt"], response=pair["rejected"])
        batch_data.extend([c_d, r_d])
        masks.extend([c_m, r_m])

    ref_futs = [
        reference_client.compute_logprobs(
            trio.ModelInput.from_ints(d.model_input.to_ints() + [int(d.loss_fn_inputs["target_tokens"].data[-1])])
        )
        for d in batch_data
    ]
    ref_lps = [[float(v) for v in f.result()[1:]] for f in ref_futs]
    loss_fn = make_preference_loss_fn(
        objective="ln_kl_dpo",
        reference_logprobs=ref_lps,
        response_masks=masks,
        dpo_beta=args.dpo_beta,
        kl_coef=args.kl_coef,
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
                "base_model": args.base_model,
                "lora_rank": args.lora_rank,
                "lookahead_steps": args.lookahead_steps,
                "max_kl": args.max_kl,
                "candidate_lrs": [2e-4, 5e-5, 1e-5],
            },
        )
        public = getattr(swanlab_run, "public", None)
        cloud = getattr(public, "cloud", None)
        swanlab_url = getattr(cloud, "experiment_url", None)
        if swanlab_url:
            print(f"[shadow-fork-live] SwanLab URL: {swanlab_url}", flush=True)

    # Step 1: main line warm-up + save shared counterfactual fork anchor.
    t0 = time.perf_counter()
    warmup_metrics = await _run_dpo_step_async(
        client=main_client,
        batch_data=batch_data,
        loss_fn=loss_fn,
        lr=5e-5,
    )
    anchor_resp = main_client.save_state(name=f"{args.swanlab_experiment_name}-fork-anchor-s1").result()
    anchor_path = str(anchor_resp.path)
    print(
        f"[shadow-fork] Step 1 warmup done ({time.perf_counter() - t0:.1f}s): "
        f"loss={warmup_metrics.get('dpo/loss', 0.0):.4f} kl={warmup_metrics.get('dpo/kl_penalty', 0.0):.4f} "
        f"anchor={anchor_path}",
        flush=True,
    )
    if swanlab_run is not None:
        import swanlab

        swanlab.log(
            {
                "main/dpo_loss": warmup_metrics.get("dpo/loss", 0.0),
                "main/ln_dpo_loss": warmup_metrics.get("dpo/ln_dpo_loss", 0.0),
                "main/kl_penalty": warmup_metrics.get("dpo/kl_penalty", 0.0),
                "main/margin": warmup_metrics.get("dpo/margin", 0.0),
                "main/lr": 5e-5,
            },
            step=1,
        )

    # Fork 3 parallel shadow branches from the exact same remote anchor.
    branches = [
        ShadowBranchSpec(name="aggressive_2e-4", config={"lr": 2e-4}),
        ShadowBranchSpec(name="balanced_5e-5", config={"lr": 5e-5}),
        ShadowBranchSpec(name="conservative_1e-5", config={"lr": 1e-5}),
    ]

    async def _fork_runner(anchor: str, spec: ShadowBranchSpec) -> dict[str, Any]:
        lr = float(spec.config["lr"])
        fork_client = await asyncio.to_thread(
            service_client.create_training_client_from_state_with_optimizer,
            anchor,
        )
        peak_kl = 0.0
        last_metrics: dict[str, float] = {}
        for look_idx in range(1, args.lookahead_steps + 1):
            last_metrics = await _run_dpo_step_async(
                client=fork_client,
                batch_data=batch_data,
                loss_fn=loss_fn,
                lr=lr,
            )
            kl_now = float(last_metrics.get("dpo/kl_penalty", 0.0))
            peak_kl = max(peak_kl, kl_now)
            print(
                f"  [branch={spec.name} lookahead {look_idx}/{args.lookahead_steps}] "
                f"loss={last_metrics.get('dpo/loss', 0.0):.4f} "
                f"ln_dpo={last_metrics.get('dpo/ln_dpo_loss', 0.0):.4f} "
                f"kl={kl_now:.4f} margin={last_metrics.get('dpo/margin', 0.0):+.4f}",
                flush=True,
            )
            if swanlab_run is not None:
                import swanlab

                swanlab.log(
                    {
                        f"shadow/{spec.name}/kl_penalty": kl_now,
                        f"shadow/{spec.name}/ln_dpo_loss": last_metrics.get("dpo/ln_dpo_loss", 0.0),
                        f"shadow/{spec.name}/margin": last_metrics.get("dpo/margin", 0.0),
                    },
                    step=1 + look_idx,
                )
        return {
            "metrics": {
                "margin": float(last_metrics.get("dpo/margin", 0.0)),
                "ln_dpo_loss": float(last_metrics.get("dpo/ln_dpo_loss", 0.0)),
                "kl_penalty": peak_kl,
                "dpo_loss": float(last_metrics.get("dpo/loss", 0.0)),
            },
            "handle": fork_client,
        }

    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    memory = ExperimentMemory(args.artifact_dir / "shadow_fork_memory.jsonl")
    orchestrator = ShadowForkOrchestrator(
        objective_metric="margin",
        objective_mode="maximize",
        constraints={"kl_penalty": ("<=", args.max_kl)},
        memory=memory,
    )
    decision = await orchestrator.run_async(
        anchor_path=anchor_path,
        branches=branches,
        branch_runner=_fork_runner,
    )
    print(f"[shadow-fork] Decision: {decision.summary}", flush=True)

    # Promote winning branch handle onto main line for follow-up step.
    post_promote_metrics: dict[str, float] = {}
    if decision.winner is not None and decision.winner.handle is not None:
        promoted_client = decision.winner.handle
        promoted_lr = float(decision.winner.config["lr"])
        post_promote_metrics = await _run_dpo_step_async(
            client=promoted_client,
            batch_data=batch_data,
            loss_fn=loss_fn,
            lr=promoted_lr,
        )
        print(
            f"[shadow-fork] Post-promotion Step 4 (branch={decision.winner.name}, lr={promoted_lr:.1e}): "
            f"loss={post_promote_metrics.get('dpo/loss', 0.0):.4f} "
            f"ln_dpo={post_promote_metrics.get('dpo/ln_dpo_loss', 0.0):.4f} "
            f"kl={post_promote_metrics.get('dpo/kl_penalty', 0.0):.4f} "
            f"margin={post_promote_metrics.get('dpo/margin', 0.0):+.4f}",
            flush=True,
        )
        if swanlab_run is not None:
            import swanlab

            swanlab.log(
                {
                    "main/dpo_loss": post_promote_metrics.get("dpo/loss", 0.0),
                    "main/ln_dpo_loss": post_promote_metrics.get("dpo/ln_dpo_loss", 0.0),
                    "main/kl_penalty": post_promote_metrics.get("dpo/kl_penalty", 0.0),
                    "main/margin": post_promote_metrics.get("dpo/margin", 0.0),
                    "main/lr": promoted_lr,
                },
                step=2 + args.lookahead_steps,
            )

    if swanlab_run is not None:
        import swanlab

        swanlab.finish()

    return {
        "swanlab_url": swanlab_url,
        "decision": decision.to_dict(),
        "post_promotion_metrics": post_promote_metrics,
        "memory_records": len(memory.records()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Counterfactual Shadow Forking on PyTRIO")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--batch-pairs", type=int, default=2)
    parser.add_argument("--lookahead-steps", type=int, default=2)
    parser.add_argument("--max-kl", type=float, default=0.15)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--artifact-dir", type=Path, default=Path("/tmp/wetrain_shadow_fork_live"))
    parser.add_argument("--swanlab-mode", choices=("cloud", "local", "disabled"), default="cloud")
    parser.add_argument("--swanlab-project", default="wetrain-pytrio-ab")
    parser.add_argument("--swanlab-experiment-name", default="wetrain-shadow-fork-qwen35-4b")
    args = parser.parse_args()

    result = asyncio.run(_run_async(args))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
