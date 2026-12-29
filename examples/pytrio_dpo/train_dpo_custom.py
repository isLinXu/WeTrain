#!/usr/bin/env python3
"""Unified Custom Preference Optimization on PyTRIO via ``forward_backward_custom``.

Follows ``SwanHubX/pytrio-skill`` custom-loss & DPO best practices:
- Pairwise batch ordering: ``[chosen_0, rejected_0, chosen_1, rejected_1, ...]``
- ``Datum.loss_fn_inputs`` contains ONLY right-shifted ``target_tokens``;
  ``response_masks`` and optional precomputed ``reference_logprobs`` are bound
  via a batch-specific closure (no network calls inside the loss callback).
- Supported objectives (``--objective``):
  1. ``ln_kl_dpo``: Length-Normalized DPO + non-negative Schulman k3 KL penalty
  2. ``simpo``: Reference-free Simple Preference Optimization with target margin
     ``--simpo-gamma`` (skips remote reference logprobs when ``--kl-coef 0``)
  3. ``ipo``: Identity Preference Optimization (quadratic margin regularization
     ``((delta_w - delta_l) - 1/(2*beta))^2``) + optional KL penalty
  4. ``cpo``: Contrastive Preference Optimization (length-normalized preference
     loss + chosen SFT NLL anchor ``--cpo-sft-weight``; reference-free when
     ``--kl-coef 0``)
  *(For online rollout GRPO / multi-turn ReTool GRPO, see
  ``examples/pytrio_grpo/train_grpo_async.py`` and
  ``examples/pytrio_retool/train_retool_async.py``.)*
- Built-in small-batch PyTorch autograd smoke test validating forward loss,
  completion gradients, exact ``0.0`` prompt-mask gradients, and KL behavior.
- Integrates WeTrain ``PyTRIOControlAdapter`` + ``StageMachineAgent`` +
  ``InterventionPolicy.stage_machine`` and preserves SwanLab cloud run URLs.

Usage:
    # 1. Local forward + gradient smoke test for all 4 objectives:
    PYTHONPATH=src python examples/pytrio_dpo/train_dpo_custom.py --smoke-test-only --objective all

    # 2. Live PyTRIO Qwen/Qwen3.5-4B SimPO (reference-free, beta=2.0, gamma=0.5):
    PYTRIO_API_KEY=... SWANLAB_API_KEY=... PYTHONPATH=src \
      python examples/pytrio_dpo/train_dpo_custom.py \
      --objective simpo --dpo-beta 2.0 --simpo-gamma 0.5 --kl-coef 0.0 \
      --steps 2 --batch-pairs 2 --swanlab-mode cloud
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from wetrain import Experiment, InterventionPolicy, StageMachineAgent
from wetrain.integrations import build_pytrio_adapter

SUPPORTED_OBJECTIVES = ("ln_kl_dpo", "simpo", "ipo", "cpo")

BUILTIN_PREFERENCE_PAIRS: list[dict[str, str]] = [
    {
        "prompt": "Explain why hash tables provide O(1) average lookup time in two concise sentences.",
        "chosen": (
            "A hash function maps each key directly to a bucket index in an underlying array, "
            "avoiding linear scans. With a good hash function and a bounded load factor, "
            "collisions stay constant on average, yielding O(1) expected lookup."
        ),
        "rejected": (
            "Hash tables are just really fast databases that sort all keys alphabetically "
            "using binary search trees and special CPU cache instructions every time you look up a key."
        ),
    },
    {
        "prompt": "What is the difference between a process and a thread?",
        "chosen": (
            "A process has its own isolated virtual address space and OS resources, whereas "
            "threads within the same process share memory and file descriptors while maintaining "
            "separate stacks and execution contexts."
        ),
        "rejected": (
            "Processes only run on multi-core CPUs while threads only run inside Python scripts "
            "and cannot share any memory with each other."
        ),
    },
    {
        "prompt": "Why do we normalize advantages in GRPO or use length normalization in DPO?",
        "chosen": (
            "Normalization prevents longer completions or higher-variance groups from dominating "
            "gradient magnitudes, reducing length bias and stabilizing policy updates."
        ),
        "rejected": (
            "Normalization is only needed to make training logs look prettier on charts and has "
            "no mathematical effect on gradients or response length."
        ),
    },
    {
        "prompt": "Give a safe Python snippet to read a UTF-8 file line by line without loading it all into memory.",
        "chosen": (
            "```python\nwith open('data.txt', 'r', encoding='utf-8') as f:\n"
            "    for line in f:\n        process(line)\n```"
        ),
        "rejected": (
            "```python\nlines = open('data.txt').read().split('\\n')\n"
            "for i in range(len(lines)):\n    process(lines[i])\n```"
        ),
    },
]


@dataclass
class CustomDPOConfig:
    base_model: str
    lora_rank: int
    objective: str
    steps: int
    batch_pairs: int
    dpo_beta: float
    kl_coef: float
    simpo_gamma: float
    cpo_sft_weight: float
    learning_rate: float
    min_lr: float
    warmup_steps: int
    grad_clip_norm: float
    seed: int
    dataset_jsonl: Path | None
    artifact_dir: Path
    swanlab_mode: str
    swanlab_project: str
    swanlab_experiment_name: str
    smoke_test_only: bool


def objective_requires_reference(objective: str, kl_coef: float) -> bool:
    """Return whether the selected objective needs remote ``reference_client.compute_logprobs``."""
    if objective in {"ln_kl_dpo", "ipo"}:
        return True
    return kl_coef > 0.0


def make_preference_loss_fn(
    *,
    objective: str = "ln_kl_dpo",
    response_masks: Sequence[np.ndarray],
    reference_logprobs: Sequence[Sequence[float]] | None = None,
    dpo_beta: float = 0.1,
    kl_coef: float = 0.05,
    simpo_gamma: float = 0.5,
    cpo_sft_weight: float = 1.0,
    kl_clamp: float = 20.0,
) -> Callable[[list[Any], list[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]]:
    """Create a batch-bound PyTorch custom loss closure for PyTRIO ``forward_backward_custom``.

    Inputs must be ordered as ``[chosen_0, rejected_0, chosen_1, rejected_1, ...]``.
    """
    if objective not in SUPPORTED_OBJECTIVES:
        raise ValueError(f"Unsupported objective {objective!r}; expected one of {SUPPORTED_OBJECTIVES}")
    if dpo_beta <= 0.0:
        raise ValueError(f"dpo_beta must be > 0, got {dpo_beta}")
    if kl_coef < 0.0:
        raise ValueError(f"kl_coef must be >= 0, got {kl_coef}")

    n_samples = len(response_masks)
    if n_samples == 0 or n_samples % 2 != 0:
        raise ValueError(f"Preference batch must have a positive even number of sequences, got {n_samples}")

    needs_ref = objective_requires_reference(objective, kl_coef)
    if needs_ref and reference_logprobs is None:
        raise ValueError(f"Objective {objective!r} with kl_coef={kl_coef} requires reference_logprobs")
    if reference_logprobs is not None and len(reference_logprobs) != n_samples:
        raise ValueError("reference_logprobs and response_masks length mismatch")

    ref_tensors = (
        [torch.as_tensor(lp, dtype=torch.float32) for lp in reference_logprobs]
        if reference_logprobs is not None
        else None
    )
    mask_tensors = [torch.as_tensor(m, dtype=torch.float32) for m in response_masks]

    def loss_fn(
        data: list[Any],
        logprobs: list[torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if len(data) != n_samples or len(logprobs) != n_samples:
            raise ValueError(
                f"Batch size mismatch: expected {n_samples}, got data={len(data)}, logprobs={len(logprobs)}"
            )

        pref_losses: list[torch.Tensor] = []
        sft_losses: list[torch.Tensor] = []
        kl_penalties: list[torch.Tensor] = []
        chosen_kls: list[torch.Tensor] = []
        rejected_kls: list[torch.Tensor] = []
        chosen_rewards: list[torch.Tensor] = []
        rejected_rewards: list[torch.Tensor] = []
        margins: list[torch.Tensor] = []
        chosen_lens: list[float] = []
        rejected_lens: list[float] = []
        correct_count = 0

        for idx in range(0, n_samples, 2):
            pi_w = logprobs[idx]
            pi_l = logprobs[idx + 1]
            device = pi_w.device
            dtype = pi_w.dtype

            mask_w = mask_tensors[idx].to(device=device, dtype=dtype)
            mask_l = mask_tensors[idx + 1].to(device=device, dtype=dtype)
            if pi_w.shape != mask_w.shape or pi_l.shape != mask_l.shape:
                raise ValueError(f"Mask/logprob shape mismatch at pair {idx // 2}")

            len_w = mask_w.sum().clamp_min(1.0)
            len_l = mask_l.sum().clamp_min(1.0)
            chosen_lens.append(float(len_w.detach().item()))
            rejected_lens.append(float(len_l.detach().item()))

            avg_pi_w = (pi_w * mask_w).sum() / len_w
            avg_pi_l = (pi_l * mask_l).sum() / len_l

            if ref_tensors is not None:
                ref_w = ref_tensors[idx].to(device=device, dtype=dtype)
                ref_l = ref_tensors[idx + 1].to(device=device, dtype=dtype)
                if pi_w.shape != ref_w.shape or pi_l.shape != ref_l.shape:
                    raise ValueError(f"Reference/logprob shape mismatch at pair {idx // 2}")
                norm_ratio_w = ((pi_w - ref_w) * mask_w).sum() / len_w
                norm_ratio_l = ((pi_l - ref_l) * mask_l).sum() / len_l

                r_w = (ref_w - pi_w).clamp(-kl_clamp, kl_clamp)
                r_l = (ref_l - pi_l).clamp(-kl_clamp, kl_clamp)
                kl_w = ((torch.exp(r_w) - r_w - 1.0) * mask_w).sum() / len_w
                kl_l = ((torch.exp(r_l) - r_l - 1.0) * mask_l).sum() / len_l
            else:
                norm_ratio_w = avg_pi_w
                norm_ratio_l = avg_pi_l
                zero = torch.zeros((), device=device, dtype=dtype)
                kl_w = zero
                kl_l = zero

            kl_pair = 0.5 * (kl_w + kl_l)
            sft_nll = -avg_pi_w

            if objective == "ln_kl_dpo":
                reward_w = dpo_beta * norm_ratio_w
                reward_l = dpo_beta * norm_ratio_l
                margin = reward_w - reward_l
                pref_loss = -F.logsigmoid(margin)
            elif objective == "simpo":
                reward_w = dpo_beta * avg_pi_w
                reward_l = dpo_beta * avg_pi_l
                margin = reward_w - reward_l
                pref_loss = -F.logsigmoid(margin - simpo_gamma)
            elif objective == "ipo":
                reward_w = dpo_beta * norm_ratio_w
                reward_l = dpo_beta * norm_ratio_l
                margin = reward_w - reward_l
                target_gap = 1.0 / (2.0 * dpo_beta)
                pref_loss = ((norm_ratio_w - norm_ratio_l) - target_gap) ** 2
            else:  # cpo
                reward_w = dpo_beta * avg_pi_w
                reward_l = dpo_beta * avg_pi_l
                margin = reward_w - reward_l
                pref_loss = -F.logsigmoid(margin) + cpo_sft_weight * sft_nll

            pref_losses.append(pref_loss)
            sft_losses.append(sft_nll)
            kl_penalties.append(kl_pair)
            chosen_kls.append(kl_w)
            rejected_kls.append(kl_l)
            chosen_rewards.append(reward_w)
            rejected_rewards.append(reward_l)
            margins.append(margin)
            if float(margin.detach().item()) > 0.0:
                correct_count += 1

        mean_pref = torch.stack(pref_losses).mean()
        mean_kl = torch.stack(kl_penalties).mean()
        total_loss = mean_pref + (kl_coef * mean_kl if kl_coef > 0.0 else 0.0)

        metrics = {
            "dpo/loss": float(total_loss.detach().item()),
            "dpo/ln_dpo_loss": float(mean_pref.detach().item()),
            "dpo/pref_loss": float(mean_pref.detach().item()),
            "dpo/sft_nll": float(torch.stack(sft_losses).mean().detach().item()),
            "dpo/kl_penalty": float(mean_kl.detach().item()),
            "dpo/kl_chosen": float(torch.stack(chosen_kls).mean().detach().item()),
            "dpo/kl_rejected": float(torch.stack(rejected_kls).mean().detach().item()),
            "dpo/accuracy": correct_count / (n_samples // 2),
            "dpo/margin": float(torch.stack(margins).mean().detach().item()),
            "dpo/chosen_reward": float(torch.stack(chosen_rewards).mean().detach().item()),
            "dpo/rejected_reward": float(torch.stack(rejected_rewards).mean().detach().item()),
            "dpo/chosen_len_mean": sum(chosen_lens) / len(chosen_lens),
            "dpo/rejected_len_mean": sum(rejected_lens) / len(rejected_lens),
        }
        return total_loss, metrics

    return loss_fn


def make_ln_kl_dpo_loss_fn(
    *,
    reference_logprobs: Sequence[Sequence[float]],
    response_masks: Sequence[np.ndarray],
    dpo_beta: float = 0.1,
    kl_coef: float = 0.05,
    kl_clamp: float = 20.0,
) -> Callable[[list[Any], list[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]]:
    """Backwards-compatible alias for ``make_preference_loss_fn(objective='ln_kl_dpo', ...)``."""
    return make_preference_loss_fn(
        objective="ln_kl_dpo",
        reference_logprobs=reference_logprobs,
        response_masks=response_masks,
        dpo_beta=dpo_beta,
        kl_coef=kl_coef,
        kl_clamp=kl_clamp,
    )


def run_local_smoke_test(
    *,
    objective: str = "ln_kl_dpo",
    dpo_beta: float = 0.1,
    kl_coef: float = 0.05,
    simpo_gamma: float = 0.5,
    cpo_sft_weight: float = 1.0,
) -> dict[str, Any]:
    """Small-batch local PyTorch smoke test verifying forward values and autograd gradients."""
    torch.manual_seed(7)
    masks = [
        np.array([0, 0, 0, 1, 1, 1, 1], dtype=np.float32),
        np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32),
        np.array([0, 0, 1, 1, 1, 1, 1], dtype=np.float32),
        np.array([0, 0, 1, 1, 1], dtype=np.float32),
    ]
    ref_lps = [
        [-2.0, -2.0, -2.0, -1.2, -1.1, -1.3, -1.0],
        [-2.0, -2.0, -2.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0],
        [-1.8, -1.8, -1.5, -1.4, -1.3, -1.2, -1.1],
        [-1.8, -1.8, -1.1, -1.2, -1.3],
    ]
    student_lps = [
        torch.tensor(
            [v + (0.15 if m == 1 else 0.5) for v, m in zip(ref, mask, strict=True)],
            dtype=torch.float32,
            requires_grad=True,
        )
        if i % 2 == 0
        else torch.tensor(
            [v + (-0.10 if m == 1 else 0.5) for v, m in zip(ref, mask, strict=True)],
            dtype=torch.float32,
            requires_grad=True,
        )
        for i, (ref, mask) in enumerate(zip(ref_lps, masks, strict=True))
    ]
    dummy_data = [object() for _ in range(4)]

    use_ref = objective_requires_reference(objective, kl_coef)
    loss_fn = make_preference_loss_fn(
        objective=objective,
        reference_logprobs=ref_lps if use_ref else None,
        response_masks=masks,
        dpo_beta=dpo_beta,
        kl_coef=kl_coef,
        simpo_gamma=simpo_gamma,
        cpo_sft_weight=cpo_sft_weight,
    )
    loss, metrics = loss_fn(dummy_data, student_lps)
    assert loss.ndim == 0, f"Loss must be scalar, got shape {loss.shape}"
    assert loss.requires_grad, "Loss tensor must retain autograd graph"
    assert math.isfinite(float(loss.detach().item())), "Loss must be finite"

    loss.backward()

    grad_norms: list[float] = []
    for idx, (lp, mask) in enumerate(zip(student_lps, masks, strict=True)):
        assert lp.grad is not None, f"Missing gradient for sequence {idx}"
        assert torch.isfinite(lp.grad).all(), f"Non-finite gradient in sequence {idx}"
        mask_t = torch.as_tensor(mask, dtype=torch.bool)
        assert torch.all(lp.grad[~mask_t] == 0.0), f"Non-zero prompt gradient in sequence {idx}"
        assert float(lp.grad[mask_t].abs().sum().item()) > 0.0, f"Zero completion gradient in sequence {idx}"
        grad_norms.append(round(float(lp.grad.norm().item()), 6))

    zero_drift_kl = 0.0
    if use_ref:
        assert metrics["dpo/kl_penalty"] > 0.0, "KL penalty should be strictly positive under drift"
        zero_drift_lps = [torch.tensor(ref, dtype=torch.float32, requires_grad=True) for ref in ref_lps]
        _, zero_metrics = loss_fn(dummy_data, zero_drift_lps)
        zero_drift_kl = round(zero_metrics["dpo/kl_penalty"], 8)
        assert abs(zero_drift_kl) < 1e-7, "KL penalty must be 0 when pi == ref"

    return {
        "objective": objective,
        "uses_reference": use_ref,
        "passed": True,
        "loss": round(float(loss.detach().item()), 6),
        "grad_norms": grad_norms,
        "metrics": {k: round(v, 6) for k, v in metrics.items()},
        "zero_drift_kl": zero_drift_kl,
    }


def _encode_dpo_example(
    tokenizer: Any,
    trio_mod: Any,
    *,
    prompt: str,
    response: str,
) -> tuple[Any, np.ndarray]:
    prompt_messages = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    full_text = tokenizer.apply_chat_template(
        [*prompt_messages, {"role": "assistant", "content": response}],
        tokenize=False,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    prompt_tokens = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    full_tokens = list(tokenizer.encode(full_text, add_special_tokens=False))
    completion_len = len(full_tokens) - len(prompt_tokens)
    if completion_len <= 0:
        raise ValueError("Preference response produced empty completion tokens")
    token_mask = [0.0] * len(prompt_tokens) + [1.0] * completion_len
    response_mask = np.asarray(token_mask[1:], dtype=np.float32)
    datum = trio_mod.Datum(
        model_input=trio_mod.ModelInput.from_ints(full_tokens[:-1]),
        loss_fn_inputs={"target_tokens": np.asarray(full_tokens[1:], dtype=np.int64)},
    )
    return datum, response_mask


def _extract_swanlab_url(swanlab_run: Any) -> str | None:
    if swanlab_run is None:
        return None
    for attr in ("url", "experiment_url"):
        direct = getattr(swanlab_run, attr, None)
        if direct:
            return str(direct)
    try:
        cloud = getattr(getattr(swanlab_run, "public", None), "cloud", None)
        url = getattr(cloud, "experiment_url", None)
        if url:
            return str(url)
    except Exception:
        pass
    try:
        run_dir = getattr(getattr(swanlab_run, "public", None), "run_dir", None)
        if run_dir:
            return str(run_dir)
    except Exception:
        pass
    return None


def load_pairs(dataset_jsonl: Path | None) -> list[dict[str, str]]:
    if dataset_jsonl is None:
        return list(BUILTIN_PREFERENCE_PAIRS)
    rows: list[dict[str, str]] = []
    with dataset_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                row = json.loads(line)
                for key in ("prompt", "chosen", "rejected"):
                    if key not in row:
                        raise ValueError(f"Missing required key {key!r} in {dataset_jsonl}")
                rows.append(row)
    return rows


def run_live_dpo(config: CustomDPOConfig) -> dict[str, Any]:
    if config.smoke_test_only:
        objectives = SUPPORTED_OBJECTIVES if config.objective == "all" else (config.objective,)
        results = {}
        for obj in objectives:
            # Use standard beta for SimPO when testing all objectives with default CLI flags.
            beta = config.dpo_beta
            kl = 0.0 if (config.objective == "all" and obj in {"simpo", "cpo"}) else config.kl_coef
            res = run_local_smoke_test(
                objective=obj,
                dpo_beta=beta,
                kl_coef=kl,
                simpo_gamma=config.simpo_gamma,
                cpo_sft_weight=config.cpo_sft_weight,
            )
            print(
                f"[smoke-test:{obj}] PASSED: loss={res['loss']} uses_ref={res['uses_reference']} "
                f"grad_norms={res['grad_norms']} kl={res['metrics']['dpo/kl_penalty']}"
            )
            results[obj] = res
        return {"smoke_tests": results}

    if config.objective == "all":
        raise ValueError("--objective all is only supported with --smoke-test-only")

    import pytrio as trio

    trio.configure(request_timeout_seconds=600, actor_event_polling_timeout_seconds=600)

    smoke = run_local_smoke_test(
        objective=config.objective,
        dpo_beta=config.dpo_beta,
        kl_coef=config.kl_coef,
        simpo_gamma=config.simpo_gamma,
        cpo_sft_weight=config.cpo_sft_weight,
    )
    print(
        f"[smoke-test:{config.objective}] PASSED: loss={smoke['loss']} "
        f"grad_norms={smoke['grad_norms']} kl={smoke['metrics']['dpo/kl_penalty']}"
    )

    pairs = load_pairs(config.dataset_jsonl)
    service_client = trio.ServiceClient()
    training_client = service_client.create_lora_training_client(
        base_model=config.base_model,
        rank=config.lora_rank,
    )
    needs_ref = objective_requires_reference(config.objective, config.kl_coef)
    reference_client = training_client.save_weights_and_get_sampling_client() if needs_ref else None
    tokenizer = training_client.get_tokenizer()

    exp = (
        Experiment(config.swanlab_experiment_name, artifact_dir=config.artifact_dir, enable_checkpoints=False)
        .model(config.base_model, lora_rank=config.lora_rank)
        .optimizer("adamw", learning_rate=config.learning_rate)
        .goal(primary_metric="dpo/loss", direction="min", target=0.0, max_steps=config.steps)
        .interventions(
            InterventionPolicy.stage_machine(
                max_calls=max(10, config.steps * 2),
                min_lr=config.min_lr,
                max_lr=config.learning_rate * 2.0,
            )
        )
        .agent(
            StageMachineAgent(
                metric="dpo/loss",
                direction="min",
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

    swanlab_run = None
    swanlab_url: str | None = None
    if config.swanlab_mode != "disabled":
        import swanlab

        swanlab_run = swanlab.init(
            project=config.swanlab_project,
            experiment_name=config.swanlab_experiment_name,
            mode=config.swanlab_mode,
            config={
                "base_model": config.base_model,
                "lora_rank": config.lora_rank,
                "objective": config.objective,
                "uses_reference": needs_ref,
                "steps": config.steps,
                "batch_pairs": config.batch_pairs,
                "dpo_beta": config.dpo_beta,
                "kl_coef": config.kl_coef,
                "simpo_gamma": config.simpo_gamma,
                "cpo_sft_weight": config.cpo_sft_weight,
                "learning_rate": config.learning_rate,
                "control_plane": "wetrain",
            },
        )
        swanlab_url = _extract_swanlab_url(swanlab_run)
        if swanlab_url:
            bridge.state.diagnostics["swanlab_url"] = swanlab_url
            print(f"[swanlab] run URL/path: {swanlab_url}")

    history: list[dict[str, Any]] = []
    try:
        for step in range(1, config.steps + 1):
            t0 = time.perf_counter()
            start = (step - 1) * config.batch_pairs
            batch_pairs = [pairs[(start + i) % len(pairs)] for i in range(config.batch_pairs)]

            datums: list[Any] = []
            response_masks: list[np.ndarray] = []
            for pair in batch_pairs:
                chosen_d, chosen_m = _encode_dpo_example(
                    tokenizer, trio, prompt=pair["prompt"], response=pair["chosen"]
                )
                rejected_d, rejected_m = _encode_dpo_example(
                    tokenizer, trio, prompt=pair["prompt"], response=pair["rejected"]
                )
                datums.extend([chosen_d, rejected_d])
                response_masks.extend([chosen_m, rejected_m])

            reference_logprobs: list[list[float]] | None = None
            if reference_client is not None:
                ref_futures = []
                for datum in datums:
                    full_ids = datum.model_input.to_ints() + [int(datum.loss_fn_inputs["target_tokens"].data[-1])]
                    ref_futures.append(reference_client.compute_logprobs(trio.ModelInput.from_ints(full_ids)))
                reference_logprobs = [[float(v) for v in fut.result()[1:]] for fut in ref_futures]

            loss_fn = make_preference_loss_fn(
                objective=config.objective,
                reference_logprobs=reference_logprobs,
                response_masks=response_masks,
                dpo_beta=config.dpo_beta,
                kl_coef=config.kl_coef,
                simpo_gamma=config.simpo_gamma,
                cpo_sft_weight=config.cpo_sft_weight,
            )

            adam_params = adapter.current_adam_params()
            consumed_lr = float(adam_params.learning_rate)
            fwdbwd_res = training_client.forward_backward_custom(datums, loss_fn).result()
            optim_res = training_client.optim_step(adam_params).result()

            step_res = adapter.report_pytrio_step(fwdbwd_res, optim_res, step=step)
            elapsed = time.perf_counter() - t0
            next_lr = adapter.adam_params.learning_rate
            step_metrics = dict(getattr(fwdbwd_res, "metrics", {}) or {})

            record = {
                "step": step,
                "consumed_lr": consumed_lr,
                "next_lr": next_lr,
                "step_seconds": round(elapsed, 2),
                "metrics": step_metrics,
            }
            history.append(record)

            if swanlab_run is not None:
                import swanlab

                swanlab.log(
                    {
                        **step_metrics,
                        "wetrain/consumed_lr": consumed_lr,
                        "wetrain/next_lr": next_lr,
                        "time/step_seconds": elapsed,
                    },
                    step=step,
                )

            print(
                f"[{config.objective} step {step}/{config.steps}] "
                f"loss={step_metrics.get('dpo/loss', float('nan')):.4f} "
                f"pref={step_metrics.get('dpo/pref_loss', float('nan')):.4f} "
                f"kl={step_metrics.get('dpo/kl_penalty', float('nan')):.5f} "
                f"acc={step_metrics.get('dpo/accuracy', float('nan')):.1%} "
                f"margin={step_metrics.get('dpo/margin', float('nan')):+.4f} "
                f"lr={consumed_lr:.2e}->{next_lr:.2e} | {elapsed:.1f}s"
            )
            if step_res.should_stop:
                break

        adapter.finish()
        return {
            "smoke_test": smoke,
            "base_model": config.base_model,
            "objective": config.objective,
            "uses_reference": needs_ref,
            "dpo_beta": config.dpo_beta,
            "kl_coef": config.kl_coef,
            "simpo_gamma": config.simpo_gamma,
            "cpo_sft_weight": config.cpo_sft_weight,
            "swanlab_url": swanlab_url,
            "interventions": dict(bridge.intervention_tracker.counts),
            "history": history,
        }
    finally:
        if swanlab_run is not None:
            swanlab_run.finish()


def parse_args() -> CustomDPOConfig:
    parser = argparse.ArgumentParser(
        description="PyTRIO forward_backward_custom Preference Optimization (LN-KL-DPO / SimPO / IPO / CPO)"
    )
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--objective", choices=(*SUPPORTED_OBJECTIVES, "all"), default="ln_kl_dpo")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-pairs", type=int, default=4)
    parser.add_argument("--dpo-beta", type=float, default=0.1)
    parser.add_argument("--kl-coef", type=float, default=0.05)
    parser.add_argument("--simpo-gamma", type=float, default=0.5, help="Target reward margin for SimPO")
    parser.add_argument("--cpo-sft-weight", type=float, default=1.0, help="Chosen SFT NLL weight for CPO")
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--min-lr", type=float, default=5e-6)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-jsonl", type=Path, default=None)
    parser.add_argument("--artifact-dir", type=Path, default=Path(".wetrain_pytrio_dpo"))
    parser.add_argument("--swanlab-mode", choices=("cloud", "local", "disabled"), default="cloud")
    parser.add_argument("--swanlab-project", default="wetrain-pytrio-dpo")
    parser.add_argument("--swanlab-experiment-name", default=None)
    parser.add_argument("--smoke-test-only", action="store_true")
    args = parser.parse_args()
    exp_name = args.swanlab_experiment_name or f"{args.objective}-b{args.dpo_beta}-kl{args.kl_coef}-qwen35-4b"
    return CustomDPOConfig(
        base_model=args.base_model,
        lora_rank=args.lora_rank,
        objective=args.objective,
        steps=args.steps,
        batch_pairs=args.batch_pairs,
        dpo_beta=args.dpo_beta,
        kl_coef=args.kl_coef,
        simpo_gamma=args.simpo_gamma,
        cpo_sft_weight=args.cpo_sft_weight,
        learning_rate=args.learning_rate,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        grad_clip_norm=args.grad_clip_norm,
        seed=args.seed,
        dataset_jsonl=args.dataset_jsonl,
        artifact_dir=args.artifact_dir,
        swanlab_mode=args.swanlab_mode,
        swanlab_project=args.swanlab_project,
        swanlab_experiment_name=exp_name,
        smoke_test_only=args.smoke_test_only,
    )


def main() -> int:
    config = parse_args()
    summary = run_live_dpo(config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
