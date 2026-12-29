#!/usr/bin/env python3
"""Multi-turn Code-Execution Agentic RL (ReTool) with PyTRIO + WeTrain + SwanLab.

Follows ``SwanHubX/pytrio-skill`` ReTool best practices:
- Up to 6 turns (``--max-turns 6``) of ``assistant -> local Python sandbox ->
  <observation>stdout</observation> -> assistant`` reasoning.
- Preserves exact sampled token prefixes across turns (never re-tokenizes prior
  assistant text).
- Strictly zeroes ``target_tokens``, ``logprobs``, and ``advantages`` on every
  prompt and tool-observation token; only assistant tokens receive training signal.
- Skips degenerate groups where all trajectories have identical outcome reward.
- Reports per-turn success rates (``turn_1..turn_6``), cumulative success rates,
  sandbox execution rates/latency, and trajectory token lengths.
- Integrates WeTrain's ``PyTRIOControlAdapter`` + ``StageMachineAgent`` +
  ``InterventionPolicy.stage_machine`` for governed LR control and paired
  checkpointing, plus optional SwanLab logging.

Usage:
    PYTRIO_API_KEY=... PYTHONPATH=src python examples/pytrio_retool/train_retool_async.py \
        --base-model Qwen/Qwen3.5-4B --max-turns 6 --batch-size 4 --group-size 4 \
        --steps 5 --swanlab-mode local
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytrio as trio

# Allow direct execution as `python examples/pytrio_retool/train_retool_async.py`.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from pytrio_retool.protocol import get_retool_stop_sequences  # noqa: E402
from pytrio_retool.rollout import (  # noqa: E402
    build_retool_datum,
    run_retool_group,
    summarize_per_turn_metrics,
)
from wetrain import Experiment, InterventionPolicy, StageMachineAgent  # noqa: E402
from wetrain.integrations import build_pytrio_adapter  # noqa: E402

trio.configure(
    request_timeout_seconds=600,
    actor_event_polling_timeout_seconds=600,
)

# Computational math problems where calling Python sandbox meaningfully helps.
BUILTIN_RETOOL_PROBLEMS: list[dict[str, str]] = [
    {"question": "Compute the exact sum of all prime numbers less than 500.", "answer": "21536"},
    {"question": "What is the remainder when 17^123 is divided by 97?", "answer": "74"},
    {"question": "How many positive integers n <= 1000 are divisible by 7 or 11, but not by 3?", "answer": "147"},
    {"question": "Find the number of trailing zeros in 1000! (1000 factorial).", "answer": "249"},
    {"question": "What is the sum of the digits of 2^100?", "answer": "115"},
    {"question": "How many distinct positive divisors does 720720 have?", "answer": "240"},
    {"question": "Compute the 30th Fibonacci number where F(1)=1, F(2)=1.", "answer": "832040"},
    {"question": "What is the greatest common divisor of 1234567890 and 9876543210?", "answer": "90"},
]


@dataclass
class ReToolConfig:
    base_model: str
    lora_rank: int
    steps: int
    batch_size: int
    group_size: int
    max_turns: int
    max_tokens_per_turn: int
    max_trajectory_tokens: int
    sandbox_timeout: float
    temperature: float
    top_p: float
    seed: int
    loss_fn: str
    learning_rate: float
    min_lr: float
    warmup_steps: int
    grad_clip_norm: float
    dataset_jsonl: Path | None
    artifact_dir: Path
    save_state_every: int
    swanlab_mode: str
    swanlab_project: str
    swanlab_experiment_name: str


def load_problems(dataset_jsonl: Path | None) -> list[dict[str, Any]]:
    if dataset_jsonl is None:
        return list(BUILTIN_RETOOL_PROBLEMS)
    rows: list[dict[str, Any]] = []
    with dataset_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"Empty dataset JSONL: {dataset_jsonl}")
    return rows


def init_swanlab(config: ReToolConfig) -> Any | None:
    if config.swanlab_mode == "disabled":
        return None
    import swanlab

    return swanlab.init(
        project=config.swanlab_project,
        experiment_name=config.swanlab_experiment_name,
        mode=config.swanlab_mode,
        config={
            "base_model": config.base_model,
            "lora_rank": config.lora_rank,
            "steps": config.steps,
            "batch_size": config.batch_size,
            "group_size": config.group_size,
            "max_turns": config.max_turns,
            "max_tokens_per_turn": config.max_tokens_per_turn,
            "loss_fn": config.loss_fn,
            "learning_rate": config.learning_rate,
            "control_plane": "wetrain",
        },
    )


async def run_retool_training(config: ReToolConfig) -> dict[str, Any]:
    np.random.seed(config.seed)
    problems = load_problems(config.dataset_jsonl)

    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config.base_model,
        rank=config.lora_rank,
    )
    tokenizer = training_client.get_tokenizer()
    sampling_params = trio.SamplingParams(
        max_tokens=config.max_tokens_per_turn,
        temperature=config.temperature,
        top_p=config.top_p,
        stop=get_retool_stop_sequences(tokenizer),
    )

    exp = (
        Experiment(
            config.swanlab_experiment_name,
            artifact_dir=config.artifact_dir,
            enable_checkpoints=config.save_state_every > 0,
        )
        .model(config.base_model, lora_rank=config.lora_rank)
        .optimizer("adamw", learning_rate=config.learning_rate)
        .goal(primary_metric="accuracy", direction="max", target=1.0, max_steps=config.steps)
        .interventions(
            InterventionPolicy.stage_machine(
                max_calls=max(10, config.steps * 2),
                min_lr=config.min_lr,
                max_lr=config.learning_rate * 2.0,
            )
        )
        .agent(
            StageMachineAgent(
                metric="accuracy",
                direction="max",
                warmup_steps=config.warmup_steps,
                target_lr=config.learning_rate,
                min_lr=config.min_lr,
                plateau_patience=3,
                enable_mild_reduce=True,
                mild_factor=0.7,
                aggressive_factor=0.5,
                cooldown_steps=1,
            )
        )
    )
    bridge = exp.bridge()
    adapter = build_pytrio_adapter(
        bridge,
        learning_rate=config.learning_rate,
        grad_clip_norm=config.grad_clip_norm,
    )

    swanlab_run = init_swanlab(config)
    history: list[dict[str, Any]] = []

    try:
        for step in range(1, config.steps + 1):
            t0 = time.perf_counter()
            start = (step - 1) * config.batch_size
            batch_rows = [problems[(start + i) % len(problems)] for i in range(config.batch_size)]

            sampling_client = await training_client.save_weights_and_get_sampling_client_async()

            groups = await asyncio.gather(
                *(
                    run_retool_group(
                        sampling_client=sampling_client,
                        tokenizer=tokenizer,
                        question=str(row["question"]),
                        ground_truth=str(row["answer"]),
                        sampling_params=sampling_params,
                        group_size=config.group_size,
                        max_turns=config.max_turns,
                        sandbox_timeout=config.sandbox_timeout,
                        max_trajectory_tokens=config.max_trajectory_tokens,
                        trio_mod=trio,
                    )
                    for row in batch_rows
                )
            )

            all_trajectories = [traj for group in groups for traj in group]
            datums: list[Any] = []
            n_degenerate = 0
            total_trainable_tokens = 0
            total_masked_tokens = 0

            for group in groups:
                if all(abs(traj.advantage) <= 1e-12 for traj in group):
                    n_degenerate += 1
                    continue
                for traj in group:
                    if traj.trainable_token_count > 0:
                        datums.append(build_retool_datum(traj, trio))
                        total_trainable_tokens += traj.trainable_token_count
                        total_masked_tokens += traj.masked_token_count

            adam_params = adapter.current_adam_params()
            consumed_lr = float(adam_params.learning_rate)
            fwd_bwd_result: Any = None
            optim_result: Any = None

            if datums:
                fwd_bwd_future = await training_client.forward_backward_async(
                    datums,
                    loss_fn=config.loss_fn,
                )
                optim_future = await training_client.optim_step_async(adam_params)
                fwd_bwd_result = await fwd_bwd_future
                optim_result = await optim_future

            turn_stats = summarize_per_turn_metrics(all_trajectories, max_turns=config.max_turns)
            mean_reward = sum(t.reward for t in all_trajectories) / max(1, len(all_trajectories))
            frac_degenerate = n_degenerate / max(1, len(groups))
            mean_traj_tokens = sum(len(t.full_tokens) for t in all_trajectories) / max(1, len(all_trajectories))

            extra_metrics: dict[str, float] = {
                "reward": mean_reward,
                "accuracy": float(turn_stats["overall_accuracy"]),
                "valid_format_rate": float(turn_stats["valid_format_rate"]),
                "frac_degenerate": frac_degenerate,
                "mean_turns": float(turn_stats["mean_turns"]),
                "mean_code_calls": float(turn_stats["mean_code_calls"]),
                "sandbox_success_rate": float(turn_stats["sandbox_success_rate"]),
                "trajectory_tokens_mean": mean_traj_tokens,
            }
            for turn_idx, tstat in turn_stats["per_turn"].items():
                extra_metrics[f"turn_{turn_idx}_success_rate"] = float(tstat["success_rate"])
                extra_metrics[f"turn_{turn_idx}_cum_success_rate"] = float(tstat["cumulative_success_rate"])

            step_res = adapter.report_pytrio_step(
                fwd_bwd_result,
                optim_result,
                step=step,
                extra_metrics=extra_metrics,
            )
            elapsed = time.perf_counter() - t0
            next_lr = adapter.adam_params.learning_rate
            trainer_metrics = dict(getattr(fwd_bwd_result, "metrics", {}) or {})

            record = {
                "step": step,
                "reward": round(mean_reward, 4),
                "accuracy": turn_stats["overall_accuracy"],
                "frac_degenerate": round(frac_degenerate, 4),
                "datums": len(datums),
                "trainable_tokens": total_trainable_tokens,
                "masked_tokens": total_masked_tokens,
                "mean_turns": turn_stats["mean_turns"],
                "mean_code_calls": turn_stats["mean_code_calls"],
                "sandbox_success_rate": turn_stats["sandbox_success_rate"],
                "per_turn": turn_stats["per_turn"],
                "consumed_lr": consumed_lr,
                "next_lr": next_lr,
                "step_seconds": round(elapsed, 2),
                "trainer_metrics": trainer_metrics,
            }
            history.append(record)

            if swanlab_run is not None:
                import swanlab

                log_payload: dict[str, float | int] = {
                    "reward/mean": mean_reward,
                    "reward/correct": float(turn_stats["overall_accuracy"]),
                    "reward/format": float(turn_stats["valid_format_rate"]),
                    "rollout/turns": float(turn_stats["mean_turns"]),
                    "rollout/code_calls": float(turn_stats["mean_code_calls"]),
                    "rollout/trajectory_tokens": mean_traj_tokens,
                    "rollout/degenerate_group_rate": frac_degenerate,
                    "sandbox/success_rate": float(turn_stats["sandbox_success_rate"]),
                    "sandbox/error_rate": float(turn_stats["sandbox_error_rate"]),
                    "sandbox/timeout_rate": float(turn_stats["sandbox_timeout_rate"]),
                    "sandbox/latency": float(turn_stats["sandbox_mean_latency_s"]),
                    "train/loss_tokens_per_rollout_batch": total_trainable_tokens,
                    "train/masked_tokens_per_rollout_batch": total_masked_tokens,
                    "wetrain/consumed_lr": consumed_lr,
                    "wetrain/next_lr": next_lr,
                    "time/step_seconds": elapsed,
                    **{f"trainer/{k}": v for k, v in trainer_metrics.items()},
                }
                for turn_idx, tstat in turn_stats["per_turn"].items():
                    log_payload[f"turns/turn_{turn_idx}_success_rate"] = float(tstat["success_rate"])
                    log_payload[f"turns/turn_{turn_idx}_cum_success_rate"] = float(tstat["cumulative_success_rate"])
                swanlab.log(log_payload, step=step)

            per_turn_str = " ".join(
                f"T{t}:{s['correct']}/{s['finished']}({s['success_rate']:.0%},cum={s['cumulative_success_rate']:.0%})"
                for t, s in turn_stats["per_turn"].items()
                if s["reached"] > 0
            )
            print(
                f"[step {step}/{config.steps}] acc={turn_stats['overall_accuracy']:.1%} "
                f"reward={mean_reward:+.3f} | degen={frac_degenerate:.0%} | datums={len(datums)} | "
                f"turns={turn_stats['mean_turns']:.2f} calls={turn_stats['mean_code_calls']:.2f} "
                f"sb_ok={turn_stats['sandbox_success_rate']:.0%} | {elapsed:.1f}s"
            )
            print(f"  per-turn: {per_turn_str}")

            if config.save_state_every > 0 and step % config.save_state_every == 0:
                save_fut = await training_client.save_state_async(name=f"{config.swanlab_experiment_name}-step-{step}")
                save_res = await save_fut
                remote_path = getattr(save_res, "path", None)
                if remote_path:
                    bridge.state.diagnostics["pytrio_remote_checkpoint_path"] = str(remote_path)
                    bridge.state.diagnostics["pytrio_remote_checkpoint_step"] = step
                adapter.publish_checkpoint(step=step, required=True)

            if step_res.should_stop:
                break

        adapter.finish()
        return {
            "base_model": config.base_model,
            "max_turns": config.max_turns,
            "steps_completed": len(history),
            "interventions": dict(bridge.intervention_tracker.counts),
            "history": history,
        }
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()


def parse_args() -> ReToolConfig:
    parser = argparse.ArgumentParser(description="Multi-turn ReTool Agentic RL with PyTRIO + WeTrain")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-tokens-per-turn", type=int, default=384)
    parser.add_argument("--max-trajectory-tokens", type=int, default=4096)
    parser.add_argument("--sandbox-timeout", type=float, default=5.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss-fn", choices=("importance_sampling", "ppo"), default="importance_sampling")
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--dataset-jsonl", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=Path(".wetrain_pytrio_retool"))
    parser.add_argument("--save-state-every", type=int, default=0)
    parser.add_argument("--swanlab-mode", choices=("local", "cloud", "disabled"), default="local")
    parser.add_argument("--swanlab-project", default="wetrain-pytrio-retool")
    parser.add_argument("--swanlab-experiment-name", default="retool-qwen35-4b-6turns")
    args = parser.parse_args()
    return ReToolConfig(
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        steps=args.steps,
        batch_size=args.batch_size,
        group_size=args.group_size,
        max_turns=args.max_turns,
        max_tokens_per_turn=args.max_tokens_per_turn,
        max_trajectory_tokens=args.max_trajectory_tokens,
        sandbox_timeout=args.sandbox_timeout,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        loss_fn=args.loss_fn,
        learning_rate=args.learning_rate,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        grad_clip_norm=args.grad_clip_norm,
        dataset_jsonl=args.dataset_jsonl,
        artifact_dir=args.artifact_dir,
        save_state_every=args.save_state_every,
        swanlab_mode=args.swanlab_mode,
        swanlab_project=args.swanlab_project,
        swanlab_experiment_name=args.swanlab_experiment_name,
    )


def main() -> int:
    config = parse_args()
    summary = asyncio.run(run_retool_training(config))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
