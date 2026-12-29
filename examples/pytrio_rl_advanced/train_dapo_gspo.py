#!/usr/bin/env python3
"""DAPO & GSPO on PyTRIO via ``forward_backward_custom`` + WeTrain Control Plane + SwanLab.

Strictly follows ``SwanHubX/pytrio-skill`` DAPO (``references/dapo.md``) and
GSPO (``references/gspo.md``) specifications:

1. **DAPO** (``--algorithm dapo``):
   - **Dynamic Sampling**: refills candidate groups up to ``--max-candidate-groups``
     until collecting ``--target-effective-groups`` groups with ``0 < correct < group_size``
     (judged by raw correctness, never masked by length shaping).
   - **Soft Overlong Punishment**: linear penalty from ``0`` to ``-1`` over the
     final ``--overlong-cache`` tokens before ``--max-tokens``.
   - **Clip-Higher** (``[0.8, 1.28]``) + **Token-level PPO reduction** via
     PyTRIO ``forward_backward_custom``.
2. **GSPO** (``--algorithm gspo``):
   - **Sequence-level geometric-mean importance ratio**:
     ``seq_ratio = exp(mean_t(current_logprob_t - sampling_logprob_t))`` over
     completion tokens ONLY (prompt tokens strictly excluded).
   - **Narrow sequence-level clipping**: ``[1 - 3e-4, 1 + 4e-4]``.
   - **Original-batch normalization denominator** (``normalization_sequences``) so
     filtering degenerate groups does not amplify gradients.

Usage:
    # Local forward + gradient smoke tests for both DAPO and GSPO:
    PYTHONPATH=src python examples/pytrio_rl_advanced/train_dapo_gspo.py --smoke-test-only --algorithm all

    # Live Qwen/Qwen3.5-4B DAPO or GSPO + SwanLab cloud:
    PYTRIO_API_KEY=... SWANLAB_API_KEY=... PYTHONPATH=src \
      python examples/pytrio_rl_advanced/train_dapo_gspo.py \
      --algorithm dapo --steps 2 --target-effective-groups 2 --group-size 4 --swanlab-mode cloud
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from wetrain import Experiment, InterventionPolicy, StageMachineAgent
from wetrain.integrations import build_pytrio_adapter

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

BUILTIN_PROBLEMS: list[dict[str, str]] = [
    {"question": "A bakery makes 17 trays of 14 muffins each, then sells 89 muffins. How many muffins remain?", "answer": "149"},
    {"question": "Find the sum of all integers from 1 to 35 that are multiples of 3.", "answer": "198"},
    {"question": "If 3x + 7 = 52, what is the value of 5x - 9?", "answer": "66"},
    {"question": "How many distinct positive divisors does 360 have?", "answer": "24"},
    {"question": "What is the remainder when 7^5 is divided by 11?", "answer": "10"},
    {"question": "In a class of 42 students, 25 play soccer, 19 play basketball, and 8 play both. How many play neither?", "answer": "6"},
    {"question": "A rectangle has perimeter 68 and area 273. What is the length of its longer side?", "answer": "21"},
    {"question": "What is the 12th term of the arithmetic sequence 4, 11, 18, 25, ...?", "answer": "81"},
    {"question": "How many 3-digit positive integers have all three digits strictly increasing from left to right?", "answer": "84"},
    {"question": "A tank is filled by pipe A in 6 hours and by pipe B in 10 hours. Together, how many minutes do they take to fill it?", "answer": "225"},
    {"question": "How many ways can 5 distinct books be arranged on a shelf if 2 specific books must stay next to each other?", "answer": "48"},
    {"question": "What is the greatest common divisor of 1071 and 462?", "answer": "21"},
]


@dataclass
class SequenceMeta:
    prompt_len: int
    completion_len: int
    sampling_logprobs: list[float]
    advantage: float
    base_reward: float
    length_penalty: float
    shaped_reward: float
    is_correct: bool
    has_valid_format: bool


@dataclass
class AdvancedRLConfig:
    algorithm: str  # "dapo" | "gspo" | "all"
    base_model: str
    lora_rank: int
    steps: int
    target_effective_groups: int
    max_candidate_groups: int
    group_size: int
    max_tokens: int
    overlong_cache: int
    temperature: float
    top_p: float
    seed: int
    learning_rate: float
    min_lr: float
    warmup_steps: int
    grad_clip_norm: float
    dapo_eps_low: float
    dapo_eps_high: float
    gspo_eps_low: float
    gspo_eps_high: float
    artifact_dir: Path
    swanlab_mode: str
    swanlab_project: str
    swanlab_experiment_name: str
    smoke_test_only: bool


def extract_boxed(text: str) -> str | None:
    matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    return matches[-1].strip() if matches else None


def normalize_answer(text: str) -> str:
    return text.replace(",", "").strip().rstrip(".")


def grade_answer(text: str, ground_truth: str) -> tuple[float, bool, bool]:
    ans = extract_boxed(text)
    if ans is None:
        return -1.0, False, False
    ok = normalize_answer(ans) == normalize_answer(ground_truth)
    return (1.0 if ok else -1.0), ok, True


def soft_overlong_penalty(completion_len: int, *, max_tokens: int, overlong_cache: int) -> float:
    """DAPO piecewise-linear soft overlong punishment in ``[-1.0, 0.0]``."""
    if overlong_cache <= 0:
        return -1.0 if completion_len > max_tokens else 0.0
    threshold = max(0, max_tokens - overlong_cache)
    if completion_len <= threshold:
        return 0.0
    if completion_len >= max_tokens:
        return -1.0
    return -(completion_len - threshold) / float(overlong_cache)


def compute_group_advantages(rewards: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Sample-std (N-1 denominator) group-relative advantages."""
    if len(rewards) <= 1:
        return [0.0 for _ in rewards]
    mean_r = statistics.mean(rewards)
    if all(abs(r - mean_r) <= 1e-12 for r in rewards):
        return [0.0 for _ in rewards]
    std_r = statistics.stdev(rewards)
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def make_dapo_loss_fn(
    metas: Sequence[SequenceMeta],
    *,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> Callable[[list[Any], list[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]]:
    """DAPO custom loss: Clip-Higher ``[1-eps_low, 1+eps_high]`` + token-level reduction."""
    if not metas:
        raise ValueError("DAPO loss requires at least one sequence")

    old_lp_tensors = [torch.as_tensor(m.sampling_logprobs, dtype=torch.float32) for m in metas]

    def loss_fn(data: list[Any], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        if len(data) != len(metas) or len(logprobs) != len(metas):
            raise ValueError("DAPO batch/metadata size mismatch")

        token_objectives: list[torch.Tensor] = []
        lower_clipped = 0
        upper_clipped = 0
        total_tokens = 0
        active_tokens = 0

        for idx, meta in enumerate(metas):
            cur_lp_full = logprobs[idx]
            comp_len = meta.completion_len
            cur_lp = cur_lp_full[-comp_len:]
            old_lp = old_lp_tensors[idx].to(device=cur_lp.device, dtype=cur_lp.dtype)
            if cur_lp.shape != old_lp.shape:
                raise ValueError(f"DAPO completion logprob shape mismatch at idx={idx}: {cur_lp.shape} vs {old_lp.shape}")

            adv = torch.full_like(cur_lp, float(meta.advantage))
            ratio = torch.exp((cur_lp - old_lp).clamp(-20.0, 20.0))
            low_bound = 1.0 - eps_low
            high_bound = 1.0 + eps_high
            clipped_ratio = torch.clamp(ratio, low_bound, high_bound)
            unclipped_obj = ratio * adv
            clipped_obj = clipped_ratio * adv
            obj = torch.minimum(unclipped_obj, clipped_obj)
            token_objectives.append(obj)

            with torch.no_grad():
                total_tokens += comp_len
                if abs(meta.advantage) > 1e-12:
                    active_tokens += comp_len
                lower_clipped += int((ratio < low_bound).sum().item())
                upper_clipped += int((ratio > high_bound).sum().item())

        all_obj = torch.cat(token_objectives, dim=0)
        loss = -all_obj.mean()

        denom = max(1, total_tokens)
        metrics = {
            "ppo/loss": float(loss.detach().item()),
            "ppo/clip_fraction": (lower_clipped + upper_clipped) / denom,
            "ppo/lower_clip_fraction": lower_clipped / denom,
            "ppo/upper_clip_fraction": upper_clipped / denom,
            "ppo/train_tokens": float(total_tokens),
            "ppo/gradient_active_tokens": float(active_tokens),
        }
        return loss, metrics

    return loss_fn


def make_gspo_loss_fn(
    metas: Sequence[SequenceMeta],
    *,
    normalization_sequences: int,
    normalization_tokens: int,
    eps_low: float = 3e-4,
    eps_high: float = 4e-4,
) -> Callable[[list[Any], list[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]]:
    """GSPO custom loss: sequence-level geometric-mean ratio, narrow clipping, original-batch denominator."""
    if not metas:
        raise ValueError("GSPO loss requires at least one sequence")
    if normalization_sequences <= 0:
        raise ValueError("normalization_sequences must be > 0")

    old_lp_tensors = [torch.as_tensor(m.sampling_logprobs, dtype=torch.float32) for m in metas]

    def loss_fn(data: list[Any], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        if len(data) != len(metas) or len(logprobs) != len(metas):
            raise ValueError("GSPO batch/metadata size mismatch")

        seq_objectives: list[torch.Tensor] = []
        seq_ratios: list[float] = []
        seq_clipped_count = 0
        token_clipped_count = 0
        train_tokens = 0

        low_bound = 1.0 - eps_low
        high_bound = 1.0 + eps_high

        for idx, meta in enumerate(metas):
            cur_lp_full = logprobs[idx]
            comp_len = meta.completion_len
            # Completion tokens ONLY; prompt tokens are excluded from sequence ratio.
            cur_lp = cur_lp_full[-comp_len:]
            old_lp = old_lp_tensors[idx].to(device=cur_lp.device, dtype=cur_lp.dtype)
            if cur_lp.shape != old_lp.shape:
                raise ValueError(f"GSPO completion logprob shape mismatch at idx={idx}: {cur_lp.shape} vs {old_lp.shape}")

            # Sequence-level geometric mean ratio: exp(mean_t(cur_lp_t - old_lp_t)).
            log_ratio = (cur_lp - old_lp).mean().clamp(-20.0, 20.0)
            seq_ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(seq_ratio, low_bound, high_bound)
            adv = torch.tensor(float(meta.advantage), device=cur_lp.device, dtype=cur_lp.dtype)
            obj = torch.minimum(seq_ratio * adv, clipped_ratio * adv)
            seq_objectives.append(obj)

            with torch.no_grad():
                r_val = float(seq_ratio.item())
                seq_ratios.append(r_val)
                train_tokens += comp_len
                if r_val < low_bound or r_val > high_bound:
                    seq_clipped_count += 1
                    token_clipped_count += comp_len

        # Normalize by original rollout sequence count (before filtering degenerate groups).
        loss = -torch.stack(seq_objectives).sum() / float(normalization_sequences)

        n_train_seq = len(metas)
        metrics = {
            "gspo/loss": float(loss.detach().item()),
            "gspo/seq_ratio_mean": sum(seq_ratios) / max(1, len(seq_ratios)),
            "gspo/sequence_clip_fraction": seq_clipped_count / max(1, n_train_seq),
            "gspo/token_clip_fraction": token_clipped_count / max(1, train_tokens),
            "gspo/train_sequences": float(n_train_seq),
            "gspo/normalization_sequences": float(normalization_sequences),
            "gspo/active_sequence_fraction": n_train_seq / float(normalization_sequences),
            "gspo/active_token_fraction": train_tokens / float(max(1, normalization_tokens)),
        }
        return loss, metrics

    return loss_fn


def run_local_smoke_test(algorithm: str) -> dict[str, Any]:
    """Local PyTorch forward + backward smoke test for DAPO or GSPO."""
    torch.manual_seed(11)
    # 2 completions with 3 prompt tokens + completion tokens (lengths 4 and 6).
    metas = [
        SequenceMeta(
            prompt_len=3,
            completion_len=4,
            sampling_logprobs=[-1.0, -1.1, -0.9, -1.2],
            advantage=0.7071,
            base_reward=1.0,
            length_penalty=0.0,
            shaped_reward=1.0,
            is_correct=True,
            has_valid_format=True,
        ),
        SequenceMeta(
            prompt_len=3,
            completion_len=6,
            sampling_logprobs=[-1.2, -1.0, -1.3, -1.1, -0.9, -1.0],
            advantage=-0.7071,
            base_reward=-1.0,
            length_penalty=-0.25,
            shaped_reward=-1.25,
            is_correct=False,
            has_valid_format=True,
        ),
    ]
    # Shifted sequence length = prompt_len - 1 + completion_len.
    # Use small on-policy logprob deltas inside GSPO's narrow [1-3e-4, 1+4e-4] clip window.
    cur_lps = [
        torch.tensor([-2.0, -2.0, -0.9999, -1.0999, -0.8999, -1.1999], dtype=torch.float32, requires_grad=True),
        torch.tensor([-2.0, -2.0, -1.2001, -1.0001, -1.3001, -1.1001, -0.9001, -1.0001], dtype=torch.float32, requires_grad=True),
    ]
    dummy_data = [object(), object()]

    if algorithm == "dapo":
        loss_fn = make_dapo_loss_fn(metas, eps_low=0.2, eps_high=0.28)
    elif algorithm == "gspo":
        loss_fn = make_gspo_loss_fn(metas, normalization_sequences=4, normalization_tokens=20)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    loss, metrics = loss_fn(dummy_data, cur_lps)
    assert loss.ndim == 0 and loss.requires_grad and math.isfinite(float(loss.detach().item()))
    loss.backward()

    grad_norms: list[float] = []
    for idx, (lp, meta) in enumerate(zip(cur_lps, metas, strict=True)):
        assert lp.grad is not None and torch.isfinite(lp.grad).all()
        obs_len = meta.prompt_len - 1
        # Prompt tokens MUST have exact 0.0 gradient.
        assert torch.all(lp.grad[:obs_len] == 0.0), f"{algorithm}: non-zero prompt grad on seq {idx}"
        assert float(lp.grad[obs_len:].abs().sum().item()) > 0.0, f"{algorithm}: zero completion grad on seq {idx}"
        grad_norms.append(round(float(lp.grad.norm().item()), 6))

    return {
        "algorithm": algorithm,
        "passed": True,
        "loss": round(float(loss.detach().item()), 6),
        "grad_norms": grad_norms,
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
    }


def _build_prompt_tokens(tokenizer: Any, question: str) -> list[int]:
    messages = [*FEWSHOT_PREFIX, {"role": "user", "content": question + QUESTION_SUFFIX}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return list(tokenizer.encode(text, add_special_tokens=False))


def _build_forward_datum(prompt_tokens: list[int], completion_tokens: list[int], trio_mod: Any) -> Any:
    obs_len = len(prompt_tokens) - 1
    input_tokens = prompt_tokens + completion_tokens[:-1]
    target_tokens = [0] * obs_len + completion_tokens
    return trio_mod.Datum(
        model_input=trio_mod.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={"target_tokens": np.asarray(target_tokens, dtype=np.int64)},
    )


def _extract_swanlab_url(swanlab_run: Any) -> str | None:
    if swanlab_run is None:
        return None
    for attr in ("url", "experiment_url"):
        val = getattr(swanlab_run, attr, None)
        if val:
            return str(val)
    try:
        url = getattr(getattr(getattr(swanlab_run, "public", None), "cloud", None), "experiment_url", None)
        if url:
            return str(url)
    except Exception:
        pass
    return None


async def _sample_one_group(
    *,
    sampling_client: Any,
    tokenizer: Any,
    row: dict[str, str],
    sampling_params: Any,
    group_size: int,
    max_tokens: int,
    overlong_cache: int,
    use_soft_overlong: bool,
    trio_mod: Any,
) -> tuple[list[int], list[list[int]], list[SequenceMeta]]:
    prompt_tokens = _build_prompt_tokens(tokenizer, row["question"])
    res = await sampling_client.sample_async(
        prompt=trio_mod.ModelInput.from_ints(prompt_tokens),
        num_samples=group_size,
        sampling_params=sampling_params,
        return_text=True,
    )
    comp_tokens_list: list[list[int]] = []
    base_rewards: list[float] = []
    penalties: list[float] = []
    shaped_rewards: list[float] = []
    correct_flags: list[bool] = []
    format_flags: list[bool] = []
    logprobs_list: list[list[float]] = []

    for seq in res.sequences:
        toks = list(seq.tokens)
        lps = [float(v) for v in seq.logprobs]
        text = seq.text if seq.text is not None else tokenizer.decode(toks, skip_special_tokens=True)
        base_r, is_ok, has_fmt = grade_answer(text, row["answer"])
        pen = soft_overlong_penalty(len(toks), max_tokens=max_tokens, overlong_cache=overlong_cache) if use_soft_overlong else 0.0
        comp_tokens_list.append(toks)
        logprobs_list.append(lps)
        base_rewards.append(base_r)
        penalties.append(pen)
        shaped_rewards.append(base_r + pen)
        correct_flags.append(is_ok)
        format_flags.append(has_fmt)

    advs = compute_group_advantages(shaped_rewards)
    metas = [
        SequenceMeta(
            prompt_len=len(prompt_tokens),
            completion_len=len(toks),
            sampling_logprobs=lps,
            advantage=adv,
            base_reward=br,
            length_penalty=pen,
            shaped_reward=sr,
            is_correct=ok,
            has_valid_format=fmt,
        )
        for toks, lps, adv, br, pen, sr, ok, fmt in zip(
            comp_tokens_list, logprobs_list, advs, base_rewards, penalties, shaped_rewards, correct_flags, format_flags, strict=True
        )
    ]
    return prompt_tokens, comp_tokens_list, metas


async def run_live_advanced_rl(config: AdvancedRLConfig) -> dict[str, Any]:
    if config.smoke_test_only:
        algs = ("dapo", "gspo") if config.algorithm == "all" else (config.algorithm,)
        results = {}
        for alg in algs:
            res = run_local_smoke_test(alg)
            print(f"[smoke-test:{alg}] PASSED: loss={res['loss']} grad_norms={res['grad_norms']}")
            results[alg] = res
        return {"smoke_tests": results}

    if config.algorithm == "all":
        raise ValueError("--algorithm all is only supported with --smoke-test-only")

    import pytrio as trio

    trio.configure(request_timeout_seconds=600, actor_event_polling_timeout_seconds=600)

    smoke = run_local_smoke_test(config.algorithm)
    print(f"[smoke-test:{config.algorithm}] PASSED: loss={smoke['loss']} grad_norms={smoke['grad_norms']}")

    np.random.seed(config.seed)
    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config.base_model,
        rank=config.lora_rank,
    )
    tokenizer = training_client.get_tokenizer()
    stop_seqs = list(dict.fromkeys([t for t in (getattr(tokenizer, "eos_token", None), "<|im_end|>") if t]))
    sampling_params = trio.SamplingParams(
        max_tokens=config.max_tokens,
        temperature=config.temperature,
        top_p=config.top_p,
        stop=stop_seqs,
    )

    exp = (
        Experiment(config.swanlab_experiment_name, artifact_dir=config.artifact_dir, enable_checkpoints=False)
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
    adapter = build_pytrio_adapter(bridge, learning_rate=config.learning_rate, grad_clip_norm=config.grad_clip_norm)

    swanlab_run = None
    swanlab_url: str | None = None
    if config.swanlab_mode != "disabled":
        import swanlab

        swanlab_run = swanlab.init(
            project=config.swanlab_project,
            experiment_name=config.swanlab_experiment_name,
            mode=config.swanlab_mode,
            config={
                "algorithm": config.algorithm,
                "base_model": config.base_model,
                "lora_rank": config.lora_rank,
                "steps": config.steps,
                "target_effective_groups": config.target_effective_groups,
                "max_candidate_groups": config.max_candidate_groups,
                "group_size": config.group_size,
                "max_tokens": config.max_tokens,
                "overlong_cache": config.overlong_cache,
                "learning_rate": config.learning_rate,
                "control_plane": "wetrain",
            },
        )
        swanlab_url = _extract_swanlab_url(swanlab_run)
        if swanlab_url:
            bridge.state.diagnostics["swanlab_url"] = swanlab_url
            print(f"[swanlab] run URL: {swanlab_url}")

    history: list[dict[str, Any]] = []
    problem_cursor = 0
    is_dapo = config.algorithm == "dapo"

    try:
        for step in range(1, config.steps + 1):
            t0 = time.perf_counter()
            sampling_client = await training_client.save_weights_and_get_sampling_client_async()

            candidate_groups = 0
            effective_groups = 0
            all_metas: list[SequenceMeta] = []
            train_datums: list[Any] = []
            train_metas: list[SequenceMeta] = []

            max_groups = config.max_candidate_groups if is_dapo else config.target_effective_groups
            while candidate_groups < max_groups:
                need = config.target_effective_groups - effective_groups if is_dapo else config.target_effective_groups
                wave = min(need, max_groups - candidate_groups)
                if wave <= 0:
                    break
                rows = [BUILTIN_PROBLEMS[(problem_cursor + i) % len(BUILTIN_PROBLEMS)] for i in range(wave)]
                problem_cursor += wave
                candidate_groups += wave

                group_results = await asyncio.gather(
                    *(
                        _sample_one_group(
                            sampling_client=sampling_client,
                            tokenizer=tokenizer,
                            row=row,
                            sampling_params=sampling_params,
                            group_size=config.group_size,
                            max_tokens=config.max_tokens,
                            overlong_cache=config.overlong_cache,
                            use_soft_overlong=is_dapo,
                            trio_mod=trio,
                        )
                        for row in rows
                    )
                )

                for prompt_tokens, comp_tokens_list, metas in group_results:
                    all_metas.extend(metas)
                    correct_count = sum(1 for m in metas if m.is_correct)
                    is_effective = (
                        0 < correct_count < len(metas)
                        if is_dapo
                        else not all(abs(m.advantage) <= 1e-12 for m in metas)
                    )
                    if is_effective:
                        effective_groups += 1
                        for toks, meta in zip(comp_tokens_list, metas, strict=True):
                            if toks:
                                train_datums.append(_build_forward_datum(prompt_tokens, toks, trio))
                                train_metas.append(meta)

                if not is_dapo or effective_groups >= config.target_effective_groups:
                    break

            norm_sequences = len(all_metas)
            norm_tokens = sum(m.completion_len for m in all_metas)
            adam_params = adapter.current_adam_params()
            consumed_lr = float(adam_params.learning_rate)
            fwdbwd_res: Any = None
            optim_res: Any = None

            if train_datums:
                loss_fn = (
                    make_dapo_loss_fn(train_metas, eps_low=config.dapo_eps_low, eps_high=config.dapo_eps_high)
                    if is_dapo
                    else make_gspo_loss_fn(
                        train_metas,
                        normalization_sequences=norm_sequences,
                        normalization_tokens=norm_tokens,
                        eps_low=config.gspo_eps_low,
                        eps_high=config.gspo_eps_high,
                    )
                )
                fwdbwd_fut = await training_client.forward_backward_custom_async(train_datums, loss_fn)
                optim_fut = await training_client.optim_step_async(adam_params)
                fwdbwd_res = await fwdbwd_fut
                optim_res = await optim_fut

            acc = sum(1 for m in all_metas if m.is_correct) / max(1, len(all_metas))
            fmt_rate = sum(1 for m in all_metas if m.has_valid_format) / max(1, len(all_metas))
            base_mean = sum(m.base_reward for m in all_metas) / max(1, len(all_metas))
            pen_mean = sum(m.length_penalty for m in all_metas) / max(1, len(all_metas))
            shaped_mean = sum(m.shaped_reward for m in all_metas) / max(1, len(all_metas))
            mean_len = norm_tokens / max(1, norm_sequences)
            eff_ratio = effective_groups / max(1, candidate_groups)
            oversample = candidate_groups / max(1, config.target_effective_groups)

            step_res = adapter.report_pytrio_step(
                fwdbwd_res,
                optim_res,
                step=step,
                extra_metrics={
                    "accuracy": acc,
                    "format_rate": fmt_rate,
                    "reward": shaped_mean,
                    "effective_group_ratio": eff_ratio,
                },
            )
            elapsed = time.perf_counter() - t0
            next_lr = adapter.adam_params.learning_rate
            trainer_metrics = dict(getattr(fwdbwd_res, "metrics", {}) or {})

            record = {
                "step": step,
                "candidate_groups": candidate_groups,
                "effective_groups": effective_groups,
                "oversample_ratio": round(oversample, 3),
                "train_sequences": len(train_datums),
                "normalization_sequences": norm_sequences,
                "accuracy": round(acc, 4),
                "format_rate": round(fmt_rate, 4),
                "reward_base_mean": round(base_mean, 4),
                "reward_length_penalty_mean": round(pen_mean, 4),
                "reward_shaped_mean": round(shaped_mean, 4),
                "mean_completion_tokens": round(mean_len, 2),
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
                        "reward/base_mean": base_mean,
                        "reward/length_penalty_mean": pen_mean,
                        "reward/shaped_mean": shaped_mean,
                        "reward/accuracy": acc,
                        "reward/format_rate": fmt_rate,
                        "rollout/candidate_groups": candidate_groups,
                        "rollout/effective_groups": effective_groups,
                        "rollout/effective_group_ratio": eff_ratio,
                        "rollout/oversample_ratio": oversample,
                        "rollout/mean_completion_tokens": mean_len,
                        "wetrain/consumed_lr": consumed_lr,
                        "wetrain/next_lr": next_lr,
                        "time/step_seconds": elapsed,
                        **trainer_metrics,
                    },
                    step=step,
                )

            print(
                f"[{config.algorithm} step {step}/{config.steps}] acc={acc:.1%} "
                f"eff_groups={effective_groups}/{candidate_groups} train_seqs={len(train_datums)}/{norm_sequences} "
                f"len={mean_len:.1f} pen={pen_mean:+.3f} lr={consumed_lr:.2e}->{next_lr:.2e} | {elapsed:.1f}s"
            )
            if step_res.should_stop:
                break

        adapter.finish()
        return {
            "smoke_test": smoke,
            "algorithm": config.algorithm,
            "base_model": config.base_model,
            "swanlab_url": swanlab_url,
            "interventions": dict(bridge.intervention_tracker.counts),
            "history": history,
        }
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()


def parse_args() -> AdvancedRLConfig:
    parser = argparse.ArgumentParser(description="DAPO & GSPO on PyTRIO forward_backward_custom + WeTrain + SwanLab")
    parser.add_argument("--algorithm", choices=("dapo", "gspo", "all"), default="dapo")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--target-effective-groups", type=int, default=2)
    parser.add_argument("--max-candidate-groups", type=int, default=6)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--overlong-cache", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=4e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--dapo-eps-low", type=float, default=0.2)
    parser.add_argument("--dapo-eps-high", type=float, default=0.28)
    parser.add_argument("--gspo-eps-low", type=float, default=3e-4)
    parser.add_argument("--gspo-eps-high", type=float, default=4e-4)
    parser.add_argument("--artifact-dir", type=Path, default=Path(".wetrain_pytrio_rl_adv"))
    parser.add_argument("--swanlab-mode", choices=("cloud", "local", "disabled"), default="cloud")
    parser.add_argument("--swanlab-project", default="wetrain-pytrio-rl")
    parser.add_argument("--swanlab-experiment-name", default=None)
    parser.add_argument("--smoke-test-only", action="store_true")
    args = parser.parse_args()
    exp_name = args.swanlab_experiment_name or f"{args.algorithm}-qwen35-4b-wetrain"
    return AdvancedRLConfig(
        algorithm=args.algorithm,
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        steps=args.steps,
        target_effective_groups=args.target_effective_groups,
        max_candidate_groups=args.max_candidate_groups,
        group_size=args.group_size,
        max_tokens=args.max_tokens,
        overlong_cache=args.overlong_cache,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        learning_rate=args.learning_rate,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        grad_clip_norm=args.grad_clip_norm,
        dapo_eps_low=args.dapo_eps_low,
        dapo_eps_high=args.dapo_eps_high,
        gspo_eps_low=args.gspo_eps_low,
        gspo_eps_high=args.gspo_eps_high,
        artifact_dir=args.artifact_dir,
        swanlab_mode=args.swanlab_mode,
        swanlab_project=args.swanlab_project,
        swanlab_experiment_name=exp_name,
        smoke_test_only=args.smoke_test_only,
    )


def main() -> int:
    config = parse_args()
    summary = asyncio.run(run_live_advanced_rl(config))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
