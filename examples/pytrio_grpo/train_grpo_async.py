#!/usr/bin/env python3
"""Async GRPO training script with PyTRIO + WeTrain Control Plane + SwanLab.

Follows PyTRIO's official async GRPO best practices (``SwanHubX/pytrio-skill``):
- Model default: ``Qwen/Qwen3.5-4B`` (LoRA)
- Rollout default: 8 prompts × 8 trajectories per step (concurrent ``sample_async``)
- Skips degenerate groups where all trajectories in a prompt have identical reward
  (zero group-relative advantage)
- Exact right-shifted ``importance_sampling`` Datum alignment with prompt zero-padding
- Double-``await`` for ``forward_backward_async`` and ``optim_step_async``
- Custom verifier plug-in (``--verifier path/to/verifier.py``)
- WeTrain control plane (``PyTRIOControlAdapter`` + ``StageMachineAgent`` +
  ``InterventionPolicy.stage_machine``) governing per-step ``AdamParams`` LR,
  cooperative early stopping, and paired remote/local checkpointing
- SwanLab tracking for reward, degenerate group fraction, completion token
  length distribution, WeTrain LR/interventions, and PyTRIO trainer metrics

Usage:
    PYTRIO_API_KEY=... PYTHONPATH=src python examples/pytrio_grpo/train_grpo_async.py \
        --base-model Qwen/Qwen3.5-4B --batch-size 8 --group-size 8 --steps 5 \
        --verifier examples/pytrio_grpo/verifier.py --swanlab-mode local
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytrio as trio

from wetrain import Experiment, InterventionPolicy, StageMachineAgent
from wetrain.integrations import build_pytrio_adapter

trio.configure(
    request_timeout_seconds=600,
    actor_event_polling_timeout_seconds=600,
)

QUESTION_SUFFIX = " Provide a numerical answer without units, written inside \\boxed{}."
FEWSHOT_PREFIX = [
    {"role": "user", "content": "How many r's are in strawberry?" + QUESTION_SUFFIX},
    {
        "role": "assistant",
        "content": (
            "<think>\n\n</think>\n\n"
            "Let's spell the word out: s-t-r-a-w-b-e-r-r-y. "
            "There are three r's. \\boxed{3}"
        ),
    },
]

# Built-in compact reasoning set (16 problems) with varied difficulty so 8x8
# smoke runs produce non-degenerate reward variance without downloading datasets.
BUILTIN_PROBLEMS: list[dict[str, str]] = [
    {"question": "A bakery makes 17 trays of 14 muffins each, then sells 89 muffins. How many muffins remain?", "answer": "149"},
    {"question": "Find the sum of all integers from 1 to 35 that are multiples of 3.", "answer": "198"},
    {"question": "If 3x + 7 = 52, what is the value of 5x - 9?", "answer": "66"},
    {"question": "A train travels 135 km in 1.5 hours and then 180 km in 2.25 hours. What is its average speed in km/h?", "answer": "84"},
    {"question": "How many distinct positive divisors does 360 have?", "answer": "24"},
    {"question": "What is the remainder when 7^5 is divided by 11?", "answer": "10"},
    {"question": "In a class of 42 students, 25 play soccer, 19 play basketball, and 8 play both. How many play neither?", "answer": "6"},
    {"question": "A rectangle has perimeter 68 and area 273. What is the length of its longer side?", "answer": "21"},
    {"question": "What is the 12th term of the arithmetic sequence 4, 11, 18, 25, ...?", "answer": "81"},
    {"question": "How many 3-digit positive integers have all three digits strictly increasing from left to right?", "answer": "84"},
    {"question": "A tank is filled by pipe A in 6 hours and by pipe B in 10 hours. Together, how many minutes do they take to fill it?", "answer": "225"},
    {"question": "What is the last two digits (as an integer) of 3^20?", "answer": "1"},
    {"question": "How many ways can 5 distinct books be arranged on a shelf if 2 specific books must stay next to each other?", "answer": "48"},
    {"question": "If a^2 + b^2 = 85 and ab = 42 with a > b > 0, what is a - b?", "answer": "1"},
    {"question": "A store discounts a 240-dollar jacket by 15% and then applies an 8% sales tax to the discounted price. What is the final price in cents?", "answer": "22032"},
    {"question": "What is the greatest common divisor of 1071 and 462?", "answer": "21"},
]


@dataclass
class GRPOConfig:
    base_model: str
    lora_rank: int
    steps: int
    batch_size: int
    group_size: int
    max_tokens: int
    temperature: float
    top_p: float
    seed: int
    learning_rate: float
    min_lr: float
    warmup_steps: int
    beta1: float
    beta2: float
    grad_clip_norm: float
    verifier_path: Path
    dataset_jsonl: Path | None
    artifact_dir: Path
    save_state_every: int
    swanlab_mode: str
    swanlab_project: str
    swanlab_experiment_name: str
    weights_name: str | None


@dataclass
class RolloutSample:
    tokens: list[int]
    logprobs: list[float]
    text: str
    reward: float
    advantage: float


def load_verifier(verifier_path: Path) -> Callable[[str, str, str, dict[str, Any] | None], float]:
    """Dynamically load a custom verifier module (``verify`` / ``grade_answer`` / ``compute_reward``)."""
    resolved = verifier_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Custom verifier file not found: {resolved}")
    spec = importlib.util.spec_from_file_location("wetrain_custom_verifier", str(resolved))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load verifier module from {resolved}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for fn_name in ("verify", "grade_answer", "compute_reward"):
        fn = getattr(module, fn_name, None)
        if callable(fn):
            def _wrapped(
                response: str,
                ground_truth: str,
                prompt: str = "",
                metadata: dict[str, Any] | None = None,
                _fn: Any = fn,
                _name: str = fn_name,
            ) -> float:
                if _name == "verify":
                    return float(_fn(response, ground_truth, prompt=prompt, metadata=metadata))
                return float(_fn(response, ground_truth))

            return _wrapped
    raise AttributeError(
        f"Verifier module {resolved} must define a callable 'verify', 'grade_answer', or 'compute_reward'"
    )


def load_problems(dataset_jsonl: Path | None) -> list[dict[str, Any]]:
    if dataset_jsonl is None:
        return list(BUILTIN_PROBLEMS)
    rows: list[dict[str, Any]] = []
    with dataset_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "question" not in row or "answer" not in row:
                raise ValueError("Each JSONL row must contain 'question' and 'answer' keys")
            rows.append(row)
    if not rows:
        raise ValueError(f"Dataset JSONL is empty: {dataset_jsonl}")
    return rows


def build_prompt_tokens(tokenizer: Any, question: str) -> list[int]:
    messages = [
        *FEWSHOT_PREFIX,
        {"role": "user", "content": question + QUESTION_SUFFIX},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
    if not prompt_tokens:
        raise ValueError("Rendered prompt_tokens is empty")
    return list(prompt_tokens)


def get_stop_sequences(tokenizer: Any) -> list[str]:
    candidates = [getattr(tokenizer, "eos_token", None), "<|im_end|>"]
    return list(dict.fromkeys([tok for tok in candidates if tok]))


async def run_prompt_rollout(
    *,
    sampling_client: Any,
    tokenizer: Any,
    row: dict[str, Any],
    sampling_params: trio.SamplingParams,
    group_size: int,
    verifier: Callable[[str, str, str, dict[str, Any] | None], float],
) -> tuple[list[int], list[RolloutSample]]:
    prompt_tokens = build_prompt_tokens(tokenizer, str(row["question"]))
    result = await sampling_client.sample_async(
        prompt=trio.ModelInput.from_ints(prompt_tokens),
        num_samples=group_size,
        sampling_params=sampling_params,
        return_text=True,
    )

    rewards: list[float] = []
    raw_samples: list[tuple[list[int], list[float], str]] = []
    for seq in result.sequences:
        text = seq.text
        if text is None:
            text = tokenizer.decode(seq.tokens, skip_special_tokens=True)
        tokens = list(seq.tokens)
        logprobs = [float(v) for v in seq.logprobs]
        if len(tokens) != len(logprobs):
            raise ValueError(f"Token/logprob length mismatch: {len(tokens)} != {len(logprobs)}")
        reward = float(verifier(text, str(row["answer"]), str(row["question"]), row))
        if not math.isfinite(reward):
            reward = 0.0
        rewards.append(reward)
        raw_samples.append((tokens, logprobs, text))

    mean_reward = sum(rewards) / max(1, len(rewards))
    samples = [
        RolloutSample(
            tokens=tokens,
            logprobs=logprobs,
            text=text,
            reward=reward,
            advantage=reward - mean_reward,
        )
        for (tokens, logprobs, text), reward in zip(raw_samples, rewards, strict=True)
    ]
    return prompt_tokens, samples


def build_grpo_datum(prompt_tokens: list[int], sample: RolloutSample) -> trio.Datum:
    if not sample.tokens:
        raise ValueError("Cannot build GRPO datum from empty completion")
    obs_len = len(prompt_tokens) - 1
    input_tokens = prompt_tokens + sample.tokens[:-1]
    target_tokens = [0] * obs_len + sample.tokens
    padded_logprobs = [0.0] * obs_len + sample.logprobs
    padded_advantages = [0.0] * obs_len + [sample.advantage] * len(sample.tokens)
    if not (len(input_tokens) == len(target_tokens) == len(padded_logprobs) == len(padded_advantages)):
        raise ValueError("GRPO datum fields must have equal token lengths")
    return trio.Datum(
        model_input=trio.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_tokens, dtype=np.int64),
            "logprobs": np.asarray(padded_logprobs, dtype=np.float32),
            "advantages": np.asarray(padded_advantages, dtype=np.float32),
        },
    )


def init_swanlab(config: GRPOConfig) -> Any | None:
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
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
            "top_p": config.top_p,
            "learning_rate": config.learning_rate,
            "min_lr": config.min_lr,
            "grad_clip_norm": config.grad_clip_norm,
            "verifier": str(config.verifier_path),
            "control_plane": "wetrain",
        },
    )


async def run_async_grpo(config: GRPOConfig) -> dict[str, Any]:
    np.random.seed(config.seed)
    verifier = load_verifier(config.verifier_path)
    problems = load_problems(config.dataset_jsonl)

    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config.base_model,
        rank=config.lora_rank,
    )
    tokenizer = training_client.get_tokenizer()
    sampling_params = trio.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        stop=get_stop_sequences(tokenizer),
    )

    exp = (
        Experiment(
            config.swanlab_experiment_name,
            artifact_dir=config.artifact_dir,
            enable_checkpoints=config.save_state_every > 0,
        )
        .model(config.base_model, lora_rank=config.lora_rank)
        .optimizer("adamw", learning_rate=config.learning_rate)
        .goal(primary_metric="reward", direction="max", target=1.0, max_steps=config.steps)
        .interventions(
            InterventionPolicy.stage_machine(
                max_calls=max(10, config.steps * 2),
                min_lr=config.min_lr,
                max_lr=config.learning_rate * 2.0,
            )
        )
        .agent(
            StageMachineAgent(
                metric="reward",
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
        beta1=config.beta1,
        beta2=config.beta2,
        grad_clip_norm=config.grad_clip_norm,
    )

    swanlab_run = init_swanlab(config)
    history: list[dict[str, Any]] = []
    saved_remote_checkpoints: list[str] = []

    try:
        for step in range(1, config.steps + 1):
            t0 = time.perf_counter()
            start_idx = (step - 1) * config.batch_size
            batch_rows = [problems[(start_idx + offset) % len(problems)] for offset in range(config.batch_size)]

            # 1. Snapshot current student LoRA weights into an async sampler.
            sampling_client = await training_client.save_weights_and_get_sampling_client_async()

            # 2. Concurrently sample batch_size × group_size trajectories.
            rollout_results = await asyncio.gather(
                *(
                    run_prompt_rollout(
                        sampling_client=sampling_client,
                        tokenizer=tokenizer,
                        row=row,
                        sampling_params=sampling_params,
                        group_size=config.group_size,
                        verifier=verifier,
                    )
                    for row in batch_rows
                )
            )

            datums: list[trio.Datum] = []
            prompt_mean_rewards: list[float] = []
            completion_lengths: list[int] = []
            n_hit_max = 0
            n_degenerate = 0

            for prompt_tokens, samples in rollout_results:
                rewards = [s.reward for s in samples]
                prompt_mean_rewards.append(sum(rewards) / max(1, len(rewards)))
                for s in samples:
                    tok_len = len(s.tokens)
                    completion_lengths.append(tok_len)
                    if tok_len >= config.max_tokens:
                        n_hit_max += 1

                # Skip degenerate groups (all rewards identical -> zero advantage).
                if all(abs(s.advantage) <= 1e-12 for s in samples):
                    n_degenerate += 1
                    continue

                for s in samples:
                    if s.tokens:
                        datums.append(build_grpo_datum(prompt_tokens, s))

            # 3. Async importance_sampling update using WeTrain-governed AdamParams.
            adam_params = adapter.current_adam_params()
            consumed_lr = float(adam_params.learning_rate)
            fwd_bwd_result: Any = None
            optim_result: Any = None
            if datums:
                fwd_bwd_future = await training_client.forward_backward_async(
                    datums,
                    loss_fn="importance_sampling",
                )
                optim_future = await training_client.optim_step_async(adam_params)
                fwd_bwd_result = await fwd_bwd_future
                optim_result = await optim_future

            mean_reward = sum(prompt_mean_rewards) / max(1, len(prompt_mean_rewards))
            frac_degenerate = n_degenerate / max(1, len(prompt_mean_rewards))
            mean_len = sum(completion_lengths) / max(1, len(completion_lengths))
            max_len = max(completion_lengths) if completion_lengths else 0
            min_len = min(completion_lengths) if completion_lengths else 0
            hit_max_frac = n_hit_max / max(1, len(completion_lengths))

            extra_metrics = {
                "reward": mean_reward,
                "frac_degenerate": frac_degenerate,
                "datums": float(len(datums)),
                "completion_tokens_mean": mean_len,
                "completion_tokens_max": float(max_len),
                "completion_tokens_min": float(min_len),
                "completion_tokens_hit_max_frac": hit_max_frac,
            }

            # 4. Report step to WeTrain control plane (updates next-step governed LR).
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
                "frac_degenerate": round(frac_degenerate, 4),
                "datums": len(datums),
                "completion_tokens_mean": round(mean_len, 2),
                "completion_tokens_max": max_len,
                "completion_tokens_hit_max_frac": round(hit_max_frac, 4),
                "consumed_lr": consumed_lr,
                "next_lr": next_lr,
                "step_seconds": round(elapsed, 2),
                "trainer_metrics": trainer_metrics,
            }
            history.append(record)

            if swanlab_run is not None:
                import swanlab

                swanlab.log(
                    {
                        "reward": mean_reward,
                        "frac_degenerate": frac_degenerate,
                        "datums": len(datums),
                        "rollout/completion_tokens_mean": mean_len,
                        "rollout/completion_tokens_max": max_len,
                        "rollout/completion_tokens_min": min_len,
                        "rollout/completion_tokens_hit_max_frac": hit_max_frac,
                        "wetrain/consumed_lr": consumed_lr,
                        "wetrain/next_lr": next_lr,
                        "wetrain/interventions": sum(bridge.intervention_tracker.counts.values()),
                        **{f"trainer/{k}": v for k, v in trainer_metrics.items()},
                    },
                    step=step,
                )

            print(
                f"[step {step}/{config.steps}] reward={mean_reward:.3f} | "
                f"degenerate={frac_degenerate:.0%} | datums={len(datums)}/{config.batch_size * config.group_size} | "
                f"len mean/max={mean_len:.1f}/{max_len} (hit_max={hit_max_frac:.0%}) | "
                f"lr={consumed_lr:.2e}->{next_lr:.2e} | {elapsed:.1f}s"
            )

            # 5. Optional paired remote save_state + WeTrain control-plane sidecar.
            if config.save_state_every > 0 and step % config.save_state_every == 0:
                save_fut = await training_client.save_state_async(name=f"{config.swanlab_experiment_name}-step-{step}")
                save_res = await save_fut
                remote_path = getattr(save_res, "path", None)
                if remote_path:
                    bridge.state.diagnostics["pytrio_remote_checkpoint_path"] = str(remote_path)
                    bridge.state.diagnostics["pytrio_remote_checkpoint_step"] = step
                    saved_remote_checkpoints.append(str(remote_path))
                adapter.publish_checkpoint(step=step, required=True)
                print(f"  [checkpoint] saved paired state: remote={remote_path}")

            if step_res.should_stop:
                print(f"WeTrain requested cooperative stop at step {step}.")
                break

        final_weights_path: str | None = None
        if config.weights_name:
            final_fut = await training_client.save_weights_for_sampler_async(name=config.weights_name)
            final_res = await final_fut
            final_weights_path = getattr(final_res, "path", None)
            print(f"Saved sampler weights: {config.weights_name} -> {final_weights_path}")

        adapter.finish()
        return {
            "base_model": config.base_model,
            "steps_completed": len(history),
            "interventions": dict(bridge.intervention_tracker.counts),
            "saved_remote_checkpoints": saved_remote_checkpoints,
            "final_weights_path": final_weights_path,
            "history": history,
        }
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()


def parse_args() -> GRPOConfig:
    default_verifier = Path(__file__).resolve().parent / "verifier.py"
    parser = argparse.ArgumentParser(description="PyTRIO Async GRPO + WeTrain Control Plane + SwanLab")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8, help="Prompts per step (default: 8)")
    parser.add_argument("--group-size", type=int, default=8, help="Trajectories per prompt (default: 8)")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--verifier", type=Path, default=default_verifier)
    parser.add_argument("--dataset-jsonl", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=Path(".wetrain_pytrio_grpo"))
    parser.add_argument("--save-state-every", type=int, default=0)
    parser.add_argument("--swanlab-mode", choices=("local", "cloud", "disabled"), default="local")
    parser.add_argument("--swanlab-project", default="wetrain-pytrio-grpo")
    parser.add_argument("--swanlab-experiment-name", default="grpo-qwen35-4b-wetrain")
    parser.add_argument("--weights-name", default=None)
    args = parser.parse_args()
    return GRPOConfig(
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        steps=args.steps,
        batch_size=args.batch_size,
        group_size=args.group_size,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        learning_rate=args.learning_rate,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        beta1=args.beta1,
        beta2=args.beta2,
        grad_clip_norm=args.grad_clip_norm,
        verifier_path=args.verifier,
        dataset_jsonl=args.dataset_jsonl,
        artifact_dir=args.artifact_dir,
        save_state_every=args.save_state_every,
        swanlab_mode=args.swanlab_mode,
        swanlab_project=args.swanlab_project,
        swanlab_experiment_name=args.swanlab_experiment_name,
        weights_name=args.weights_name,
    )


def main() -> int:
    config = parse_args()
    summary = asyncio.run(run_async_grpo(config))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
