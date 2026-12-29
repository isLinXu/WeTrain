#!/usr/bin/env python3
"""Online PyTRIO RLVR component experiments with optional critic calibration.

Use --smoke-test for local autograd without service access. The report launcher
uses shared initial weights and a screened pool. Sampling budgets can differ
because dynamic replacement adds groups and curriculum varies group sizes.
See the v0.1.0 report archive for the study settings.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from examples.pytrio_code_rl.mbpp_verifier import verify as verify_code  # noqa: E402
from examples.pytrio_grpo.verifier import verify as verify_math  # noqa: E402
from examples.pytrio_icvl.icvl_core import (  # noqa: E402
    CriticCalibrationGate,
    PrivilegedEvalPair,
    TrajectoryRecord,
    build_two_fold_privileged_pairs,
    compute_gated_hybrid_advantages,
    compute_token_level_gae,
    locate_counterfactual_error_step,
    make_icvl_bce_loss_fn,
    make_token_level_ppo_loss_fn,
    normalize_token_advantages,
)

from wetrain import InterventionPolicy, KLDivergenceGuard  # noqa: E402
from wetrain.agents.collapse_monitor import CollapseSpectralMonitor  # noqa: E402
from wetrain.core.experiment import Experiment  # noqa: E402
from wetrain.governance import FlightRecorder, PreCommitGate, PreCommitGatePolicy  # noqa: E402
from wetrain.integrations import build_pytrio_adapter  # noqa: E402
from wetrain.orchestration.rlvr_curriculum import RLVRCurriculumController  # noqa: E402

SYSTEM_PROMPTS: dict[str, str] = {
    "math": (
        "You are a competition mathematics solver. Solve the problem step by step "
        "concisely and put your final answer inside \\boxed{...}."
    ),
    "science": (
        "You are an expert science reasoner. Think concisely step by step and put "
        "ONLY the single correct option letter (e.g. A, B, C, or D) inside \\boxed{...}."
    ),
    "code": (
        "You are an expert Python programmer. Write clean, correct Python code inside "
        "a single ```python ... ``` code block that satisfies all requirements."
    ),
}


def _dataset_domain(dataset: str) -> str:
    if dataset in {"mbpp", "humaneval"}:
        return "code"
    if dataset == "arc_challenge":
        return "science"
    return "math"


def _verify_problem(dataset: str, response: str, problem: dict[str, Any]) -> float:
    domain = _dataset_domain(dataset)
    if domain == "code":
        return float(
            verify_code(
                response,
                str(problem.get("answer", "")),
                prompt=str(problem.get("question", "")),
                metadata=problem,
            )
        )
    return float(verify_math(response, str(problem.get("answer", "")), prompt=str(problem.get("question", ""))))


def compute_rollout_length_stats(token_lengths: list[int], *, max_tokens: int) -> dict[str, float]:
    """Compute response length and truncation statistics for long-CoT monitoring."""
    if not token_lengths:
        return {
            "mean_response_tokens": 0.0,
            "max_response_tokens": 0.0,
            "truncation_rate": 0.0,
        }
    trunc_threshold = max(1, int(max_tokens) - 2)
    truncated = sum(1 for length in token_lengths if int(length) >= trunc_threshold)
    return {
        "mean_response_tokens": round(sum(token_lengths) / len(token_lengths), 2),
        "max_response_tokens": float(max(token_lengths)),
        "truncation_rate": round(truncated / len(token_lengths), 4),
    }


def select_golden_zone_problems(
    problems: list[dict[str, Any]],
    pass_rates: dict[str, float],
    *,
    min_pass: float = 0.15,
    max_pass: float = 0.85,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter problems to the RLVR golden learning zone ``[min_pass, max_pass]``.

    Excludes trivial all-1 problems and impossible all-0 problems that produce
    zero-variance groups and waste rollout budget. Falls back gracefully to any
    mixed-outcome ``(0, 1)`` problems or the original pool if no problem falls
    strictly inside ``[min_pass, max_pass]``.
    """
    all_zero = 0
    all_one = 0
    golden: list[dict[str, Any]] = []
    mixed_any: list[dict[str, Any]] = []
    rates_before: list[float] = []

    for prob in problems:
        pid = str(prob["id"])
        rate = float(pass_rates.get(pid, 0.5))
        rates_before.append(rate)
        if rate <= 1e-6:
            all_zero += 1
        elif rate >= 1.0 - 1e-6:
            all_one += 1
        else:
            mixed_any.append(prob)
            if min_pass - 1e-9 <= rate <= max_pass + 1e-9:
                golden.append(prob)

    fallback = False
    if golden:
        selected = golden
    elif mixed_any:
        selected = mixed_any
        fallback = True
    else:
        selected = list(problems)
        fallback = True

    rates_after = [float(pass_rates.get(str(p["id"]), 0.5)) for p in selected]
    stats = {
        "total_screened": len(problems),
        "all_zero_count": all_zero,
        "all_one_count": all_one,
        "golden_zone_count": len(golden),
        "selected_count": len(selected),
        "fallback_used": fallback,
        "min_pass": min_pass,
        "max_pass": max_pass,
        "mean_pass_rate_before": round(sum(rates_before) / max(1, len(rates_before)), 4),
        "mean_pass_rate_after": round(sum(rates_after) / max(1, len(rates_after)), 4),
    }
    return selected, stats


def _format_actor_prompt(tokenizer: Any, question: str, *, dataset: str = "math500") -> list[int]:
    sys_prompt = SYSTEM_PROMPTS[_dataset_domain(dataset)]
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question.strip()},
    ]
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return list(tokenizer.encode(text, add_special_tokens=False))
        except TypeError:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            return list(tokenizer.encode(text, add_special_tokens=False))
    return list(tokenizer.encode(f"{sys_prompt}\n\nProblem: {question.strip()}\nSolution:\n"))


def _load_tokenizer_safe(client: Any, model_name: str) -> Any:
    """Use a trusted tokenizer. Loading model-specific Python code is opt-in."""
    from transformers import AutoTokenizer

    try:
        return client.get_tokenizer()
    except ValueError as exc:
        if "trust_remote_code" not in str(exc) or os.getenv("WETRAIN_TRUST_REMOTE_CODE") != "1":
            raise
        return AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)


def _resolve_anchor_token_id(tokenizer: Any) -> int:
    ids = tokenizer.encode("1", add_special_tokens=False)
    if not ids:
        raise RuntimeError("Could not encode anchor token '1' with critic tokenizer")
    return int(ids[-1])


def _build_critic_datum(
    pytrio_types: Any,
    critic_tokenizer: Any,
    pair: PrivilegedEvalPair,
    anchor_token_id: int,
    *,
    max_resp_tokens: int = 256,
) -> tuple[Any, int]:
    """Build a causal PyTRIO Datum whose target_tokens at response positions are ``anchor_token_id``."""
    prefix_ids = list(critic_tokenizer.encode(pair.context_prefix, add_special_tokens=False))
    resp_ids = list(critic_tokenizer.encode(pair.target.response_text, add_special_tokens=False))[:max_resp_tokens]
    if not resp_ids:
        resp_ids = [anchor_token_id]

    full_input = prefix_ids + resp_ids
    # Keep prefix targets as next-token shift (weight=0 in loss_fn), and set every
    # response position target to ``anchor_token_id`` so exp(logprob_t) = V(s_t | I).
    prefix_targets = (prefix_ids[1:] + [resp_ids[0]]) if len(prefix_ids) > 1 else [resp_ids[0]]
    if len(prefix_targets) < len(prefix_ids):
        prefix_targets = prefix_targets + [resp_ids[0]] * (len(prefix_ids) - len(prefix_targets))
    target_tokens = prefix_targets[: len(prefix_ids)] + [anchor_token_id] * len(resp_ids)
    weights = [0.0] * len(prefix_ids) + [1.0] * len(resp_ids)

    datum = pytrio_types.Datum(
        model_input=pytrio_types.ModelInput.from_ints(full_input),
        loss_fn_inputs={
            "target_tokens": pytrio_types.TensorData(data=target_tokens, dtype="int64", shape=[len(target_tokens)]),
            "weights": pytrio_types.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
        },
    )
    return datum, len(resp_ids)


def _build_actor_datum(
    pytrio_types: Any,
    prompt_ids: list[int],
    response_ids: list[int],
) -> Any:
    full_tokens = prompt_ids + response_ids
    model_input = full_tokens[:-1]
    target_tokens = full_tokens[1:]
    weights = [0.0] * (len(prompt_ids) - 1) + [1.0] * len(response_ids)
    return pytrio_types.Datum(
        model_input=pytrio_types.ModelInput.from_ints(model_input),
        loss_fn_inputs={
            "target_tokens": pytrio_types.TensorData(data=target_tokens, dtype="int64", shape=[len(target_tokens)]),
            "weights": pytrio_types.TensorData(data=weights, dtype="float32", shape=[len(weights)]),
        },
    )


def _align_critic_values_to_actor_tokens(critic_values: list[float], actor_len: int) -> list[float]:
    """Piecewise-linearly resample critic token values to match actor token length (cross-tokenizer safe)."""
    if actor_len <= 0:
        return []
    if not critic_values:
        return [0.5] * actor_len
    if len(critic_values) == actor_len:
        return list(critic_values)
    c_len = len(critic_values)
    out: list[float] = []
    for i in range(actor_len):
        pos = (i / max(1, actor_len - 1)) * (c_len - 1) if actor_len > 1 else 0.0
        lo = int(math.floor(pos))
        hi = min(c_len - 1, lo + 1)
        frac = pos - lo
        out.append(critic_values[lo] * (1.0 - frac) + critic_values[hi] * frac)
    return out


def _sample_group(
    pytrio_types: Any,
    sampling_client: Any,
    actor_tokenizer: Any,
    problem: dict[str, Any],
    *,
    group_size: int,
    max_tokens: int,
    temperature: float,
) -> tuple[list[int], list[TrajectoryRecord]]:
    prompt_ids = _format_actor_prompt(actor_tokenizer, problem["question"])
    params = pytrio_types.SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=0.95)
    resp = sampling_client.sample(
        prompt=pytrio_types.ModelInput.from_ints(prompt_ids),
        num_samples=group_size,
        sampling_params=params,
    ).result()

    records: list[TrajectoryRecord] = []
    for idx, seq in enumerate(resp.sequences):
        tok_ids = [int(t) for t in seq.tokens]
        lps = [float(x) for x in (seq.logprobs or [0.0] * len(tok_ids))]
        if len(lps) != len(tok_ids):
            lps = (lps + [0.0] * len(tok_ids))[: len(tok_ids)]
        text = actor_tokenizer.decode(tok_ids, skip_special_tokens=True)
        reward = float(verify_math(text, problem["answer"], prompt=problem["question"]))
        records.append(
            TrajectoryRecord(
                prompt_id=str(problem["id"]),
                traj_id=f"{problem['id']}_g{idx}",
                prompt_text=str(problem["question"]),
                response_text=text,
                response_token_ids=tok_ids,
                sampling_logprobs=lps,
                reward=reward,
            )
        )
    return prompt_ids, records


def _eval_critic_forward_values(
    pytrio_types: Any,
    critic_client: Any,
    critic_tokenizer: Any,
    pairs: list[PrivilegedEvalPair],
    anchor_token_id: int,
    *,
    max_resp_tokens: int = 512,
) -> tuple[list[list[float]], float, float]:
    """Frozen-critic forward-only pass (zero backprop) returning per-token V(s_t|I), BCE & Brier."""
    datums: list[Any] = []
    comp_lens: list[int] = []
    for pair in pairs:
        d, clen = _build_critic_datum(
            pytrio_types,
            critic_tokenizer,
            pair,
            anchor_token_id,
            max_resp_tokens=max_resp_tokens,
        )
        datums.append(d)
        comp_lens.append(clen)

    fwd_out = critic_client.forward(datums, "cross_entropy").result()
    outputs = fwd_out.loss_fn_outputs
    all_values: list[list[float]] = []
    bce_sum = 0.0
    brier_sum = 0.0
    tok_count = 0

    for idx, pair in enumerate(pairs):
        clen = comp_lens[idx]
        raw_lp = outputs[idx]["logprobs"]
        if hasattr(raw_lp, "tolist"):
            lp_list = [float(x) for x in raw_lp.tolist()]
        elif isinstance(raw_lp, dict) and "data" in raw_lp:
            lp_list = [float(x) for x in raw_lp["data"]]
        else:
            lp_list = [float(x) for x in raw_lp]
        resp_lps = lp_list[-clen:]
        vals = [min(1.0 - 1e-6, max(1e-6, math.exp(min(-1e-6, max(-20.0, lp))))) for lp in resp_lps]
        all_values.append(vals)

        r = float(pair.target.reward)
        for v in vals:
            bce_sum += -(r * math.log(v) + (1.0 - r) * math.log(1.0 - v))
            brier_sum += (v - r) ** 2
            tok_count += 1

    denom = max(1, tok_count)
    return all_values, bce_sum / denom, brier_sum / denom


def _evaluate_heldout(
    pytrio_types: Any,
    sampling_client: Any,
    actor_tokenizer: Any,
    eval_problems: list[dict[str, Any]],
    *,
    dataset: str = "math500",
    max_tokens: int,
    eval_k: int = 1,
) -> float:
    pass1, _, _ = _evaluate_heldout_detailed(
        pytrio_types,
        sampling_client,
        actor_tokenizer,
        eval_problems,
        dataset=dataset,
        max_tokens=max_tokens,
        eval_k=eval_k,
    )
    return pass1


def _evaluate_heldout_detailed(
    pytrio_types: Any,
    sampling_client: Any,
    actor_tokenizer: Any,
    eval_problems: list[dict[str, Any]],
    *,
    dataset: str = "math500",
    max_tokens: int,
    eval_k: int = 1,
) -> tuple[float, dict[str, float], list[dict[str, Any]]]:
    k = max(1, int(eval_k))
    params = (
        pytrio_types.SamplingParams(max_tokens=max_tokens, temperature=0.0, top_p=1.0)
        if k == 1
        else pytrio_types.SamplingParams(max_tokens=max_tokens, temperature=0.6, top_p=0.95)
    )
    futures = [
        sampling_client.sample(
            prompt=pytrio_types.ModelInput.from_ints(
                _format_actor_prompt(actor_tokenizer, prob["question"], dataset=dataset)
            ),
            num_samples=k,
            sampling_params=params,
        )
        for prob in eval_problems
    ]
    total_correct = 0
    total_samples = 0
    lengths: list[int] = []
    per_problem: list[dict[str, Any]] = []
    trunc_threshold = max(1, int(max_tokens) - 2)
    for prob, fut in zip(eval_problems, futures, strict=True):
        resp = fut.result()
        p_correct = 0
        p_lengths: list[int] = []
        p_trunc = 0
        for seq in resp.sequences:
            toks = [int(t) for t in seq.tokens]
            p_lengths.append(len(toks))
            lengths.append(len(toks))
            if len(toks) >= trunc_threshold:
                p_trunc += 1
            text = actor_tokenizer.decode(toks, skip_special_tokens=True)
            if _verify_problem(dataset, text, prob) >= 0.5:
                p_correct += 1
        n_seq = max(1, len(resp.sequences))
        total_correct += p_correct
        total_samples += n_seq
        per_problem.append(
            {
                "problem_id": str(prob["id"]),
                "correct_count": p_correct,
                "total_samples": n_seq,
                "pass_rate": round(p_correct / n_seq, 4),
                "pass_at_k": 1 if p_correct > 0 else 0,
                "mean_tokens": round(sum(p_lengths) / max(1, len(p_lengths)), 2),
                "truncation_rate": round(p_trunc / n_seq, 4),
            }
        )
    avg_score = total_correct / max(1, total_samples)
    return avg_score, compute_rollout_length_stats(lengths, max_tokens=max_tokens), per_problem


def _run_counterfactual_diagnostic(
    pytrio_types: Any,
    critic_client: Any,
    critic_tokenizer: Any,
    anchor_token_id: int,
) -> dict[str, Any]:
    """Zero-shot counterfactual error-step localization diagnostic (dropped minus sign at step 2)."""
    prompt = "Compute (12 - 5) * 4 - 9."
    ref_pos = TrajectoryRecord(
        prompt_id="cf",
        traj_id="ref_pos",
        prompt_text=prompt,
        response_text="Step 1: 12 - 5 = 7. Step 2: 7 * 4 = 28. Step 3: 28 - 9 = 19. \\boxed{19}",
        response_token_ids=[1],
        sampling_logprobs=[0.0],
        reward=1.0,
    )
    ref_neg = TrajectoryRecord(
        prompt_id="cf",
        traj_id="ref_neg",
        prompt_text=prompt,
        response_text="Step 1: 12 - 5 = 7. Step 2: 7 * 4 = 28. Step 3: 28 + 9 = 37. \\boxed{37}",
        response_token_ids=[1],
        sampling_logprobs=[0.0],
        reward=0.0,
    )
    # Corrupted target: step 0 clean, step 1 clean, step 2 drops minus sign (+ 9 instead of - 9)
    steps = [
        "Step 1: 12 - 5 = 7.",
        " Step 2: 7 * 4 = 28.",
        " Step 3: 28 + 9 = 37. \\boxed{37}",
    ]
    step_means: list[float] = []
    prefix_so_far = ""
    for idx, seg in enumerate(steps):
        prefix_so_far += seg
        target = TrajectoryRecord(
            prompt_id="cf",
            traj_id=f"cf_step_{idx}",
            prompt_text=prompt,
            response_text=prefix_so_far,
            response_token_ids=[1],
            sampling_logprobs=[0.0],
            reward=0.0,
        )
        pairs = build_two_fold_privileged_pairs([target, ref_pos, ref_neg], max_refs=2)
        target_pair = [p for p in pairs if p.target.traj_id == target.traj_id][0]
        vals, _, _ = _eval_critic_forward_values(
            pytrio_types, critic_client, critic_tokenizer, [target_pair], anchor_token_id
        )
        step_means.append(round(vals[0][-1], 4))

    pred_step, min_delta = locate_counterfactual_error_step(step_means)
    return {
        "true_corrupted_step": 2,
        "predicted_error_step": pred_step,
        "exact_hit": pred_step == 2,
        "min_delta_v": round(min_delta, 4),
        "step_values": step_means,
    }


def _run_local_smoke_test() -> int:
    """Zero-credit local PyTorch autograd verification of the full ICVL pipeline."""
    from examples.pytrio_icvl.icvl_core import (
        build_two_fold_privileged_pairs,
        compute_token_level_gae,
        make_icvl_bce_loss_fn,
        make_token_level_ppo_loss_fn,
        normalize_token_advantages,
    )

    group = [
        TrajectoryRecord(
            prompt_id="smoke",
            traj_id=f"s{i}",
            prompt_text="Solve 3x = 27.",
            response_text=f"Step 1: x = {9 if i % 2 == 0 else 8}. \\boxed{{{9 if i % 2 == 0 else 8}}}",
            response_token_ids=[1, 2, 3, 4],
            sampling_logprobs=[-0.5, -0.4, -0.3, -0.2],
            reward=1.0 if i % 2 == 0 else 0.0,
        )
        for i in range(8)
    ]
    pairs = build_two_fold_privileged_pairs(group, max_refs=4)
    assert len(pairs) == 8 and all(p.target.traj_id not in p.reference_ids for p in pairs)

    lps = [torch.tensor([-1.5, -0.8, -0.6, -0.5, -0.4], requires_grad=True) for _ in pairs]
    bce_fn = make_icvl_bce_loss_fn([(4, p.target.reward) for p in pairs])
    bce_loss, bce_metrics = bce_fn(["d"] * len(pairs), lps)
    bce_loss.backward()
    assert all(lp.grad is not None and float(lp.grad[0].item()) == 0.0 for lp in lps)

    td0_advs = normalize_token_advantages(
        [compute_token_level_gae([0.5, 0.6, 0.7, 0.8], terminal_reward=p.target.reward, lam=0.0) for p in pairs]
    )
    actor_lps = [torch.tensor([-1.0, -0.5, -0.4, -0.3, -0.2], requires_grad=True) for _ in pairs]
    ppo_fn = make_token_level_ppo_loss_fn(
        [4] * len(pairs),
        [p.target.sampling_logprobs for p in pairs],
        td0_advs,
    )
    ppo_loss, ppo_metrics = ppo_fn(["a"] * len(pairs), actor_lps)
    ppo_loss.backward()
    print(
        json.dumps(
            {
                "smoke_test": "PASS",
                "bce_metrics": bce_metrics,
                "ppo_metrics": ppo_metrics,
            },
            indent=2,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Two-Stage ICVL on PyTRIO (Qwen/Qwen4-35B-A3B + Qwen/Qwen3.5-4B Critic)"
    )
    parser.add_argument("--smoke-test", action="store_true", help="Run zero-credit local PyTorch autograd smoke test.")
    parser.add_argument("--actor-model", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--critic-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument(
        "--dataset",
        default="math500",
        choices=("math500", "gsm8k", "arc_challenge", "mbpp", "humaneval", "builtin"),
    )
    parser.add_argument("--ood-datasets", default="", help="Comma-separated OOD datasets for cross-benchmark eval.")
    parser.add_argument("--ood-eval-problems", type=int, default=24)
    parser.add_argument("--train-problems", type=int, default=12)
    parser.add_argument("--eval-problems", type=int, default=12)
    parser.add_argument("--eval-offset", type=int, default=200)
    parser.add_argument("--group-size", type=int, default=6)
    parser.add_argument("--max-refs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument(
        "--critic-max-resp-tokens",
        type=int,
        default=512,
        help="Max response tokens encoded per trajectory in the ICVL critic.",
    )
    parser.add_argument(
        "--skip-stage1-k-sweep",
        action="store_true",
        help="When loading a pretrained critic, only evaluate k=max_refs once (fast Stage 1).",
    )
    parser.add_argument("--critic-steps", type=int, default=4)
    parser.add_argument("--actor-steps", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--critic-lr", type=float, default=2e-4)
    parser.add_argument("--actor-lr", type=float, default=4e-5)
    parser.add_argument("--critic-state-path", default="", help="Optional pretrained critic state URI to skip Stage 1.")
    parser.add_argument(
        "--filter-hard-pool",
        action="store_true",
        help="Screen training problems with initial policy and keep golden-zone [hard-min-pass, hard-max-pass] pool.",
    )
    parser.add_argument(
        "--screen-group-size", type=int, default=4, help="Rollouts per problem during hard-pool screening."
    )
    parser.add_argument("--hard-min-pass", type=float, default=0.15)
    parser.add_argument("--hard-max-pass", type=float, default=0.85)
    parser.add_argument(
        "--mid-eval-every",
        type=int,
        default=0,
        help="Optional step interval for mid-run held-out Pass@1 evaluation (0 disables).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--eval-k",
        type=int,
        default=1,
        help="Samples per held-out problem (1=greedy Pass@1; >1=temp 0.6 avg@K & pass@K).",
    )
    parser.add_argument(
        "--save-eval-dir",
        default="",
        help="Optional directory to save per-problem evaluation JSONL files for statistical tests.",
    )
    parser.add_argument(
        "--arms",
        default="grpo,icvl_td0,icvl_gae",
        help="Comma-separated arms (grpo, dapo_dynamic, icvl_td0, icvl_gae, wetrain_icvl_hybrid, wetrain_no_surprisal, curr_fixed_g, dr_grpo).",
    )
    parser.add_argument("--swanlab-project", default="wetrain-icvl-qwen4-35b")
    parser.add_argument("--swanlab-mode", default="disabled", choices=("cloud", "local", "disabled"))
    args = parser.parse_args(argv)

    if args.smoke_test:
        return _run_local_smoke_test()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    import pytrio
    from examples.pytrio_grpo.benchmark_wetrain_grpo import load_benchmark_problems
    from pytrio import types as pytrio_types

    cache_dir = Path("artifacts/icvl_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    train_probs = load_benchmark_problems(
        dataset=args.dataset, split="test", num_problems=args.train_problems, offset=0, cache_dir=cache_dir
    )
    eval_probs = load_benchmark_problems(
        dataset=args.dataset,
        split="test",
        num_problems=args.eval_problems,
        offset=args.eval_offset,
        cache_dir=cache_dir,
    )
    ood_names = [d.strip() for d in args.ood_datasets.split(",") if d.strip()]
    ood_eval_sets: dict[str, list[dict[str, Any]]] = {
        od: load_benchmark_problems(
            dataset=od, split="test", num_problems=args.ood_eval_problems, offset=0, cache_dir=cache_dir
        )
        for od in ood_names
    }

    service = pytrio.ServiceClient()
    print(
        f"[ICVL] Initializing Actor={args.actor_model} & Cross-Size Critic={args.critic_model} (rank={args.lora_rank})",
        flush=True,
    )
    actor_client = service.create_lora_training_client(base_model=args.actor_model, rank=args.lora_rank)
    if args.critic_state_path:
        critic_client = service.create_training_client_from_state(args.critic_state_path)
    else:
        critic_client = service.create_lora_training_client(base_model=args.critic_model, rank=args.lora_rank)

    actor_tok = _load_tokenizer_safe(actor_client, args.actor_model)
    critic_tok = _load_tokenizer_safe(critic_client, args.critic_model)
    critic_client.__dict__["_tokenizer_vocab_size"] = int(getattr(critic_tok, "vocab_size", len(critic_tok)))
    anchor_tok_id = _resolve_anchor_token_id(critic_tok)

    # Save shared initial Actor anchor so all arms start from identical LoRA weights.
    init_actor_anchor = actor_client.save_state("icvl-actor-init").result().path
    init_sampler = actor_client.save_weights_and_get_sampling_client()
    base_eval_pass1, base_eval_len_stats, base_eval_records = _evaluate_heldout_detailed(
        pytrio_types,
        init_sampler,
        actor_tok,
        eval_probs,
        dataset=args.dataset,
        max_tokens=args.max_tokens,
        eval_k=args.eval_k,
    )
    if args.save_eval_dir:
        eval_out_dir = Path(args.save_eval_dir)
        eval_out_dir.mkdir(parents=True, exist_ok=True)
        (eval_out_dir / "base_eval.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in base_eval_records) + "\n",
            encoding="utf-8",
        )
    base_ood_pass1 = {
        od: _evaluate_heldout(pytrio_types, init_sampler, actor_tok, probs, dataset=od, max_tokens=args.max_tokens)
        for od, probs in ood_eval_sets.items()
    }
    print(
        f"[ICVL] Base {args.actor_model} Held-Out Pass@1 ({args.dataset}, {len(eval_probs)} probs, "
        f"max_tokens={args.max_tokens}): {base_eval_pass1:.4f} "
        f"(mean_toks={base_eval_len_stats['mean_response_tokens']:.1f}, "
        f"trunc={base_eval_len_stats['truncation_rate'] * 100:.1f}%)"
        + (f" | OOD={json.dumps({k: round(v, 4) for k, v in base_ood_pass1.items()})}" if base_ood_pass1 else ""),
        flush=True,
    )

    # =========================================================================
    # OPTIONAL HARD-PROBLEM GOLDEN-ZONE SCREENING (Iso-Pool across all arms)
    # =========================================================================
    hard_pool_stats: dict[str, Any] | None = None
    screened_counts: dict[str, tuple[int, int]] = {}
    screened_groups_for_stage1: list[list[TrajectoryRecord]] = []
    if args.filter_hard_pool:
        t_screen = perf_counter()
        model_slug = args.actor_model.replace("/", "_")
        screen_cache = (
            cache_dir
            / f"hard_pool_{args.dataset}_{model_slug}_n{len(train_probs)}_t{args.max_tokens}_g{args.screen_group_size}.json"
        )
        pass_rates_map: dict[str, float] = {}
        screen_lengths: list[int] = []
        if screen_cache.is_file():
            cached_payload = json.loads(screen_cache.read_text(encoding="utf-8"))
            pass_rates_map = {str(k): float(v) for k, v in cached_payload.get("pass_rates", {}).items()}
            screened_counts = {str(k): (int(v[0]), int(v[1])) for k, v in cached_payload.get("counts", {}).items()}
            screen_len_stats = cached_payload.get("length_stats", {})
            print(f"[Hard-Pool Screening] Loaded cached screening stats from {screen_cache}", flush=True)
        else:
            sc_params = pytrio_types.SamplingParams(max_tokens=args.max_tokens, temperature=0.8, top_p=0.95)
            sc_prompts = [_format_actor_prompt(actor_tok, p["question"], dataset=args.dataset) for p in train_probs]
            sc_futures = [
                init_sampler.sample(
                    prompt=pytrio_types.ModelInput.from_ints(p_ids),
                    num_samples=args.screen_group_size,
                    sampling_params=sc_params,
                )
                for p_ids in sc_prompts
            ]
            for prob, fut in zip(train_probs, sc_futures, strict=True):
                resp = fut.result()
                grp: list[TrajectoryRecord] = []
                for idx, seq in enumerate(resp.sequences):
                    tok_ids = [int(t) for t in seq.tokens]
                    screen_lengths.append(len(tok_ids))
                    lps = [float(x) for x in (seq.logprobs or [0.0] * len(tok_ids))]
                    if len(lps) != len(tok_ids):
                        lps = (lps + [0.0] * len(tok_ids))[: len(tok_ids)]
                    text = actor_tok.decode(tok_ids, skip_special_tokens=True)
                    reward = _verify_problem(args.dataset, text, prob)
                    grp.append(
                        TrajectoryRecord(
                            prompt_id=str(prob["id"]),
                            traj_id=f"{prob['id']}_sc{idx}",
                            prompt_text=str(prob["question"]),
                            response_text=text,
                            response_token_ids=tok_ids,
                            sampling_logprobs=lps,
                            reward=reward,
                        )
                    )
                pid = str(prob["id"])
                correct_n = sum(1 for r in grp if r.reward >= 0.5)
                pass_rates_map[pid] = correct_n / max(1, len(grp))
                screened_counts[pid] = (correct_n, len(grp))
                if len({r.reward for r in grp}) >= 2:
                    screened_groups_for_stage1.append(grp)
            screen_len_stats = compute_rollout_length_stats(screen_lengths, max_tokens=args.max_tokens)
            screen_cache.write_text(
                json.dumps(
                    {
                        "pass_rates": pass_rates_map,
                        "counts": {k: [v[0], v[1]] for k, v in screened_counts.items()},
                        "length_stats": screen_len_stats,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        train_probs, hard_pool_stats = select_golden_zone_problems(
            train_probs,
            pass_rates_map,
            min_pass=args.hard_min_pass,
            max_pass=args.hard_max_pass,
        )
        hard_pool_stats["screening_wall_clock_s"] = round(perf_counter() - t_screen, 2)
        hard_pool_stats["length_stats"] = screen_len_stats
        print(
            f"[Hard-Pool Screening ({hard_pool_stats['screening_wall_clock_s']}s)] "
            f"selected={hard_pool_stats['selected_count']}/{hard_pool_stats['total_screened']} "
            f"(all_0={hard_pool_stats['all_zero_count']}, all_1={hard_pool_stats['all_one_count']}, "
            f"golden={hard_pool_stats['golden_zone_count']}) | "
            f"mean_pass {hard_pool_stats['mean_pass_rate_before']:.3f} -> {hard_pool_stats['mean_pass_rate_after']:.3f} | "
            f"len_stats={json.dumps(screen_len_stats)}",
            flush=True,
        )

    # =========================================================================
    # STAGE 1: Offline ICVL Critic Pretraining (k=0 vs k=max_refs ablation)
    # =========================================================================
    # Concurrent offline rollout sampling for Stage 1 (reuse screened mixed groups whenever available)
    t_stage1 = perf_counter()
    all_sampled_groups: list[list[TrajectoryRecord]] = []
    offline_groups: list[list[TrajectoryRecord]] = []
    if len(screened_groups_for_stage1) >= 3:
        offline_groups = list(screened_groups_for_stage1)
        all_sampled_groups = list(offline_groups)
        print(
            f"[Stage 1 Sampling] Reused all {len(offline_groups)} mixed-outcome groups from Hard-Pool screening "
            f"(zero extra rollouts)",
            flush=True,
        )
    else:
        stage1_candidates = train_probs[: min(len(train_probs), max(8, args.critic_steps))]
        s1_params = pytrio_types.SamplingParams(max_tokens=args.max_tokens, temperature=0.8, top_p=0.95)
        s1_prompts = [_format_actor_prompt(actor_tok, p["question"], dataset=args.dataset) for p in stage1_candidates]
        s1_futures = [
            init_sampler.sample(
                prompt=pytrio_types.ModelInput.from_ints(p_ids),
                num_samples=args.group_size,
                sampling_params=s1_params,
            )
            for p_ids in s1_prompts
        ]
        for prob, fut in zip(stage1_candidates, s1_futures, strict=True):
            resp = fut.result()
            grp = []
            for idx, seq in enumerate(resp.sequences):
                tok_ids = [int(t) for t in seq.tokens]
                lps = [float(x) for x in (seq.logprobs or [0.0] * len(tok_ids))]
                if len(lps) != len(tok_ids):
                    lps = (lps + [0.0] * len(tok_ids))[: len(tok_ids)]
                text = actor_tok.decode(tok_ids, skip_special_tokens=True)
                reward = _verify_problem(args.dataset, text, prob)
                grp.append(
                    TrajectoryRecord(
                        prompt_id=str(prob["id"]),
                        traj_id=f"{prob['id']}_g{idx}",
                        prompt_text=str(prob["question"]),
                        response_text=text,
                        response_token_ids=tok_ids,
                        sampling_logprobs=lps,
                        reward=reward,
                    )
                )
            all_sampled_groups.append(grp)
            if len({r.reward for r in grp}) >= 2:
                offline_groups.append(grp)
        if not offline_groups:
            offline_groups = all_sampled_groups[:2]
        print(
            f"[Stage 1 Sampling] Collected {len(offline_groups)}/{len(stage1_candidates)} mixed-outcome groups "
            f"({len(offline_groups) * args.group_size} trajectories)",
            flush=True,
        )

    # Hold out up to 2 mixed groups as independent critic validation set to stabilize Brier & separation
    val_n = 2 if len(offline_groups) >= 5 else 1
    critic_val_grps = offline_groups[-val_n:]
    critic_train_grps = offline_groups[:-val_n] if len(offline_groups) > val_n else offline_groups

    k_sweep = (
        [args.max_refs]
        if (args.skip_stage1_k_sweep and args.critic_state_path)
        else sorted({0, 1, min(2, args.max_refs), args.max_refs})
    )
    eval_pairs_by_k = {
        k: [p for vg in critic_val_grps for p in build_two_fold_privileged_pairs(vg, max_refs=k)] for k in k_sweep
    }
    init_bce_k0 = 0.0
    init_bce_k = 0.0
    init_scaling: dict[str, dict[str, float]] = {}
    if not args.critic_state_path:
        for k in k_sweep:
            _, bce_val, brier_val = _eval_critic_forward_values(
                pytrio_types,
                critic_client,
                critic_tok,
                eval_pairs_by_k[k],
                anchor_tok_id,
                max_resp_tokens=args.critic_max_resp_tokens,
            )
            init_scaling[f"k={k}"] = {"bce": round(bce_val, 4), "brier": round(brier_val, 4)}
            if k == 0:
                init_bce_k0 = bce_val
            if k == args.max_refs:
                init_bce_k = bce_val
        print(f"[Stage 1 Pre-Train Scaling] {json.dumps(init_scaling)}", flush=True)

    critic_history: list[dict[str, float]] = []
    if not args.critic_state_path:
        for c_step in range(1, args.critic_steps + 1):
            grp = critic_train_grps[(c_step - 1) % len(critic_train_grps)]
            pairs = build_two_fold_privileged_pairs(grp, max_refs=args.max_refs)
            datums_and_lens = [
                _build_critic_datum(
                    pytrio_types,
                    critic_tok,
                    p,
                    anchor_tok_id,
                    max_resp_tokens=args.critic_max_resp_tokens,
                )
                for p in pairs
            ]
            datums = [d for d, _ in datums_and_lens]
            targets = [(clen, p.target.reward) for (_, clen), p in zip(datums_and_lens, pairs, strict=True)]
            fb_res = critic_client.forward_backward_custom(datums, make_icvl_bce_loss_fn(targets)).result()
            critic_client.optim_step(pytrio_types.AdamParams(learning_rate=args.critic_lr)).result()
            m = {k: float(v) for k, v in fb_res.metrics.items()}
            critic_history.append(m)
            print(
                f"[Stage 1 Step {c_step}/{args.critic_steps}] bce={m.get('icvl/bce_loss', 0.0):.4f} "
                f"brier={m.get('icvl/brier_score', 0.0):.4f} sep={m.get('icvl/value_separation', 0.0):.4f}",
                flush=True,
            )

    post_scaling: dict[str, dict[str, float]] = {}
    post_bce_k0 = 0.0
    post_bce_k = 0.0
    post_brier_k = 0.0
    post_val_sep_k = 0.0
    for k in k_sweep:
        vals_k, bce_val, brier_val = _eval_critic_forward_values(
            pytrio_types,
            critic_client,
            critic_tok,
            eval_pairs_by_k[k],
            anchor_tok_id,
            max_resp_tokens=args.critic_max_resp_tokens,
        )
        post_scaling[f"k={k}"] = {"bce": round(bce_val, 4), "brier": round(brier_val, 4)}
        if k == 0:
            post_bce_k0 = bce_val
        if k == args.max_refs:
            post_bce_k = bce_val
            post_brier_k = brier_val
            pos_v = [v for p, vs in zip(eval_pairs_by_k[k], vals_k, strict=True) if p.target.reward >= 0.5 for v in vs]
            neg_v = [v for p, vs in zip(eval_pairs_by_k[k], vals_k, strict=True) if p.target.reward < 0.5 for v in vs]
            post_val_sep_k = (sum(pos_v) / max(1, len(pos_v))) - (sum(neg_v) / max(1, len(neg_v)))
    if args.critic_state_path and not init_scaling:
        init_scaling = dict(post_scaling)
        init_bce_k0 = post_bce_k0
        init_bce_k = post_bce_k

    cal_gate = CriticCalibrationGate(max_val_brier=0.22, min_value_separation=0.12, max_alpha=0.50)
    cal_decision = cal_gate.evaluate(val_brier=post_brier_k, val_separation=post_val_sep_k)

    pretrained_critic_anchor = (
        args.critic_state_path or critic_client.save_state("icvl-critic-pretrained").result().path
    )
    cf_diag = _run_counterfactual_diagnostic(pytrio_types, critic_client, critic_tok, anchor_tok_id)
    stage1_s = round(perf_counter() - t_stage1, 2)
    print(
        f"[Stage 1 Post-Train ({stage1_s}s)] Scaling={json.dumps(post_scaling)} | "
        f"CalibrationGate: {cal_decision.reason} | "
        f"Counterfactual Hit={cf_diag['exact_hit']} (pred={cf_diag['predicted_error_step']}, "
        f"vals={cf_diag['step_values']}) | critic_anchor={pretrained_critic_anchor}",
        flush=True,
    )

    # =========================================================================
    # STAGE 2: Online Frozen-Critic Policy Optimization on Qwen/Qwen4-35B-A3B
    # =========================================================================
    arm_names = [a.strip() for a in args.arms.split(",") if a.strip()]
    arm_results: dict[str, Any] = {}

    swanlab_mod = None
    if args.swanlab_mode != "disabled":
        try:
            import swanlab as swanlab_mod  # type: ignore[no-redef]

            api_key = os.environ.get("SWANLAB_API_KEY")
            if api_key and args.swanlab_mode == "cloud":
                swanlab_mod.login(api_key=api_key, save=False)
        except Exception as exc:
            print(f"[SwanLab] unavailable ({exc}); continuing without SwanLab")
            swanlab_mod = None

    for arm in arm_names:
        t_arm = perf_counter()
        # PyTRIO v0.2.x uses create_training_client_from_state() instead of deprecated load_state().
        arm_actor_client = service.create_training_client_from_state(init_actor_anchor)
        # Pre-populate cached_property to avoid pytrio calling get_tokenizer() without trust_remote_code on Qwen4.
        arm_actor_client.__dict__["_tokenizer_vocab_size"] = int(getattr(actor_tok, "vocab_size", len(actor_tok)))
        run_url = None
        if swanlab_mod is not None:
            run = swanlab_mod.init(
                project=args.swanlab_project,
                experiment_name=f"{arm}-{args.actor_model.split('/')[-1]}-{args.dataset}",
                config={
                    "arm": arm,
                    "actor_model": args.actor_model,
                    "critic_model": args.critic_model,
                    "dataset": args.dataset,
                    "max_tokens": args.max_tokens,
                    "filter_hard_pool": args.filter_hard_pool,
                    "train_pool_size": len(train_probs),
                    "eval_pool_size": len(eval_probs),
                    "group_size": args.group_size,
                    "max_refs": args.max_refs,
                    "actor_steps": args.actor_steps,
                    "actor_lr": args.actor_lr,
                    "seed": args.seed,
                    "eval_k": args.eval_k,
                },
                mode=args.swanlab_mode,
            )
            run_url = getattr(getattr(run, "public", None), "cloud", None)
            run_url = getattr(run_url, "experiment_url", None)
            swanlab_mod.log(
                {
                    "eval/heldout_pass1": base_eval_pass1,
                    "eval/truncation_rate": base_eval_len_stats["truncation_rate"],
                    "eval/mean_response_tokens": base_eval_len_stats["mean_response_tokens"],
                },
                step=0,
            )

        with tempfile.TemporaryDirectory(prefix=f"wetrain_icvl_{arm}_") as tmp:
            gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.25, kl_metric="actor/kl", anchor_interval_steps=2))
            gate.record_anchor(step=0, path=init_actor_anchor)
            collapse = CollapseSpectralMonitor()
            recorder = FlightRecorder(Path(tmp) / f"{arm}.wtflight.jsonl")
            exp = (
                Experiment(f"icvl-{arm}", artifact_dir=Path(tmp), enable_checkpoints=False)
                .model(args.actor_model)
                .optimizer("adamw", learning_rate=args.actor_lr)
                .goal(primary_metric="train/pass_rate", direction="max", target=1.0, max_steps=args.actor_steps + 5)
                .interventions(
                    InterventionPolicy.learning_rate(max_calls=3, cooldown_steps=0, min_lr=1e-5, max_lr=args.actor_lr)
                )
                .agent(
                    KLDivergenceGuard(max_kl=0.25, metric="actor/kl", reduce_factor=0.5, min_lr=1e-5, cooldown_steps=0)
                )
            )
            adapter = build_pytrio_adapter(exp.bridge(), learning_rate=args.actor_lr, pre_commit_gate=gate)

            step_logs: list[dict[str, Any]] = []
            mid_evals: list[dict[str, Any]] = []
            non_empty_steps = 0
            total_rollouts = 0
            effective_rollouts = 0
            all_step_lengths: list[int] = []
            curriculum = (
                RLVRCurriculumController(
                    min_group_size=args.group_size if arm == "curr_fixed_g" else max(2, args.group_size // 2),
                    max_group_size=args.group_size,
                )
                if arm in {"wetrain_icvl_hybrid", "wetrain_no_surprisal", "curr_fixed_g"}
                else None
            )
            prob_by_id = {str(p["id"]): p for p in train_probs}
            all_prob_ids = [str(p["id"]) for p in train_probs]
            if curriculum is not None:
                # Seed curriculum posteriors from screening / Stage 1 offline sampling (zero extra rollouts!)
                seeded_ids: set[str] = set()
                for pid in all_prob_ids:
                    if pid in screened_counts:
                        c_n, t_n = screened_counts[pid]
                        curriculum.update(pid, correct_count=c_n, total_count=t_n)
                        seeded_ids.add(pid)
                for grp in all_sampled_groups:
                    if grp and grp[0].prompt_id in prob_by_id and grp[0].prompt_id not in seeded_ids:
                        correct_n = sum(1 for r in grp if r.reward >= 0.5)
                        curriculum.update(grp[0].prompt_id, correct_count=correct_n, total_count=len(grp))

            for step in range(1, args.actor_steps + 1):
                sampler = arm_actor_client.save_weights_and_get_sampling_client()
                actor_datums: list[Any] = []
                comp_lens: list[int] = []
                samp_lps: list[list[float]] = []
                raw_advs: list[list[float]] = []
                rollout_texts: list[str] = []
                step_rewards: list[float] = []
                step_lengths: list[int] = []

                if curriculum is not None:
                    plans = curriculum.select_batch(all_prob_ids, batch_size=args.batch_size)
                    batch_probs = [prob_by_id[plan.problem_id] for plan in plans]
                    batch_group_sizes = [int(plan.group_size) for plan in plans]
                else:
                    batch_probs = [
                        train_probs[((step - 1) * args.batch_size + b_idx) % len(train_probs)]
                        for b_idx in range(args.batch_size)
                    ]
                    batch_group_sizes = [args.group_size] * len(batch_probs)
                b_params = pytrio_types.SamplingParams(max_tokens=args.max_tokens, temperature=0.8, top_p=0.95)
                b_prompts = [_format_actor_prompt(actor_tok, p["question"], dataset=args.dataset) for p in batch_probs]
                b_futures = [
                    sampler.sample(
                        prompt=pytrio_types.ModelInput.from_ints(p_ids),
                        num_samples=g_size,
                        sampling_params=b_params,
                    )
                    for p_ids, g_size in zip(b_prompts, batch_group_sizes, strict=True)
                ]
                sampled_triples: list[tuple[dict[str, Any], list[int], list[TrajectoryRecord]]] = []
                active_group_count = 0
                for prob, p_ids, fut in zip(batch_probs, b_prompts, b_futures, strict=True):
                    resp = fut.result()
                    grp = []
                    for idx, seq in enumerate(resp.sequences):
                        tok_ids = [int(t) for t in seq.tokens]
                        lps = [float(x) for x in (seq.logprobs or [0.0] * len(tok_ids))]
                        if len(lps) != len(tok_ids):
                            lps = (lps + [0.0] * len(tok_ids))[: len(tok_ids)]
                        text = actor_tok.decode(tok_ids, skip_special_tokens=True)
                        reward = _verify_problem(args.dataset, text, prob)
                        grp.append(
                            TrajectoryRecord(
                                prompt_id=str(prob["id"]),
                                traj_id=f"{prob['id']}_g{idx}",
                                prompt_text=str(prob["question"]),
                                response_text=text,
                                response_token_ids=tok_ids,
                                sampling_logprobs=lps,
                                reward=reward,
                            )
                        )
                    sampled_triples.append((prob, p_ids, grp))
                    if grp and max(r.reward for r in grp) - min(r.reward for r in grp) >= 1e-6:
                        active_group_count += 1

                # DAPO Dynamic Sampling: oversample replacement prompts if degenerate groups occurred
                if (
                    arm == "dapo_dynamic"
                    and active_group_count < len(batch_probs)
                    and len(train_probs) > len(batch_probs)
                ):
                    missing = len(batch_probs) - active_group_count
                    used_ids = {str(p["id"]) for p in batch_probs}
                    candidates = [p for p in train_probs if str(p["id"]) not in used_ids]
                    if candidates:
                        offset = ((step - 1) * args.batch_size) % len(candidates)
                        extra_probs = [
                            candidates[(offset + i) % len(candidates)] for i in range(min(missing, len(candidates)))
                        ]
                        extra_prompts = [
                            _format_actor_prompt(actor_tok, p["question"], dataset=args.dataset) for p in extra_probs
                        ]
                        extra_futs = [
                            sampler.sample(
                                prompt=pytrio_types.ModelInput.from_ints(p_ids),
                                num_samples=args.group_size,
                                sampling_params=b_params,
                            )
                            for p_ids in extra_prompts
                        ]
                        for prob, p_ids, fut in zip(extra_probs, extra_prompts, extra_futs, strict=True):
                            resp = fut.result()
                            grp = []
                            for idx, seq in enumerate(resp.sequences):
                                tok_ids = [int(t) for t in seq.tokens]
                                lps = [float(x) for x in (seq.logprobs or [0.0] * len(tok_ids))]
                                if len(lps) != len(tok_ids):
                                    lps = (lps + [0.0] * len(tok_ids))[: len(tok_ids)]
                                text = actor_tok.decode(tok_ids, skip_special_tokens=True)
                                reward = _verify_problem(args.dataset, text, prob)
                                grp.append(
                                    TrajectoryRecord(
                                        prompt_id=str(prob["id"]),
                                        traj_id=f"{prob['id']}_dapo{idx}",
                                        prompt_text=str(prob["question"]),
                                        response_text=text,
                                        response_token_ids=tok_ids,
                                        sampling_logprobs=lps,
                                        reward=reward,
                                    )
                                )
                            sampled_triples.append((prob, p_ids, grp))

                for prob, p_ids, grp in sampled_triples:
                    total_rollouts += len(grp)
                    rewards = [r.reward for r in grp]
                    step_rewards.extend(rewards)
                    step_lengths.extend(len(r.response_token_ids) for r in grp)
                    all_step_lengths.extend(len(r.response_token_ids) for r in grp)
                    rollout_texts.extend(r.response_text for r in grp)
                    if curriculum is not None:
                        curriculum.update(
                            str(prob["id"]),
                            correct_count=sum(1 for r in rewards if r >= 0.5),
                            total_count=len(rewards),
                        )

                    # Skip degenerate all-0 or all-1 groups identically across ALL arms
                    if max(rewards) - min(rewards) < 1e-6:
                        continue
                    effective_rollouts += len(grp)

                    if arm in {"grpo", "dapo_dynamic", "dr_grpo"}:
                        mean_r = sum(rewards) / len(rewards)
                        std_r = (
                            1.0
                            if arm in {"dapo_dynamic", "dr_grpo"}
                            else ((sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5 + 1e-6)
                        )
                        for traj in grp:
                            a = (traj.reward - mean_r) / std_r
                            actor_datums.append(_build_actor_datum(pytrio_types, p_ids, traj.response_token_ids))
                            comp_lens.append(len(traj.response_token_ids))
                            samp_lps.append(traj.sampling_logprobs)
                            raw_advs.append([a] * len(traj.response_token_ids))
                    elif arm in {"wetrain_icvl_hybrid", "wetrain_no_surprisal", "curr_fixed_g"}:
                        mean_r = sum(rewards) / len(rewards)
                        std_r = (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5 + 1e-6
                        seq_advs = [(t.reward - mean_r) / std_r for t in grp]
                        icvl_tok_advs: list[list[float]] = [[] for _ in grp]
                        if cal_decision.alpha > 0.0:
                            pairs = build_two_fold_privileged_pairs(grp, max_refs=args.max_refs)
                            critic_vals_list, _, _ = _eval_critic_forward_values(
                                pytrio_types, critic_client, critic_tok, pairs, anchor_tok_id
                            )
                            by_id = {
                                p.target.traj_id: compute_token_level_gae(
                                    _align_critic_values_to_actor_tokens(cv, len(p.target.response_token_ids)),
                                    terminal_reward=p.target.reward,
                                    gamma=1.0,
                                    lam=0.5,
                                )
                                for p, cv in zip(pairs, critic_vals_list, strict=True)
                            }
                            icvl_tok_advs = [by_id[t.traj_id] for t in grp]
                        hybrid_advs = compute_gated_hybrid_advantages(
                            grpo_seq_advantages=seq_advs,
                            icvl_token_advantages=icvl_tok_advs,
                            sampling_logprobs=[t.sampling_logprobs for t in grp],
                            alpha=cal_decision.alpha,
                            surprisal_beta=0.0 if arm in {"wetrain_no_surprisal", "curr_fixed_g"} else 0.25,
                        )
                        for traj, tok_adv in zip(grp, hybrid_advs, strict=True):
                            actor_datums.append(_build_actor_datum(pytrio_types, p_ids, traj.response_token_ids))
                            comp_lens.append(len(traj.response_token_ids))
                            samp_lps.append(traj.sampling_logprobs)
                            raw_advs.append(tok_adv)
                    else:
                        lam = 0.0 if arm == "icvl_td0" else 0.95
                        pairs = build_two_fold_privileged_pairs(grp, max_refs=args.max_refs)
                        # Frozen 4B Critic forward-only pass (no gradients!)
                        critic_vals_list, _, _ = _eval_critic_forward_values(
                            pytrio_types, critic_client, critic_tok, pairs, anchor_tok_id
                        )
                        for pair, c_vals in zip(pairs, critic_vals_list, strict=True):
                            traj = pair.target
                            aligned_vals = _align_critic_values_to_actor_tokens(c_vals, len(traj.response_token_ids))
                            tok_adv = compute_token_level_gae(
                                aligned_vals, terminal_reward=traj.reward, gamma=1.0, lam=lam
                            )
                            actor_datums.append(_build_actor_datum(pytrio_types, p_ids, traj.response_token_ids))
                            comp_lens.append(len(traj.response_token_ids))
                            samp_lps.append(traj.sampling_logprobs)
                            raw_advs.append(tok_adv)

                pass_rate = sum(step_rewards) / max(1, len(step_rewards))
                len_stats = compute_rollout_length_stats(step_lengths, max_tokens=args.max_tokens)
                col_rep = collapse.observe(step=step, rollout_texts=rollout_texts)
                step_metrics: dict[str, float] = {
                    "train/pass_rate": pass_rate,
                    "train/mean_response_tokens": len_stats["mean_response_tokens"],
                    "train/truncation_rate": len_stats["truncation_rate"],
                    "train/effective_rollout_ratio": round(effective_rollouts / max(1, total_rollouts), 4),
                    "collapse/severity_num": {"healthy": 0.0, "warning": 1.0, "critical": 2.0}.get(
                        col_rep.severity, 0.0
                    ),
                }

                if actor_datums:
                    non_empty_steps += 1
                    norm_advs = normalize_token_advantages(raw_advs)
                    ppo_fn = make_token_level_ppo_loss_fn(comp_lens, samp_lps, norm_advs)
                    fb_res = arm_actor_client.forward_backward_custom(actor_datums, ppo_fn).result()
                    step_metrics.update({k: float(v) for k, v in fb_res.metrics.items()})
                    dec = adapter.evaluate_pre_commit(step_metrics, step=step)
                    if dec is not None and not dec.commit:
                        if dec.should_rollback and dec.safe_anchor_path:
                            arm_actor_client = service.create_training_client_from_state(dec.safe_anchor_path)
                            arm_actor_client.__dict__["_tokenizer_vocab_size"] = int(
                                getattr(actor_tok, "vocab_size", len(actor_tok))
                            )
                            gate.reset_reject_streak()
                        optim_res = None
                    else:
                        optim_res = arm_actor_client.optim_step(
                            pytrio_types.AdamParams(learning_rate=adapter.current_adam_params().learning_rate)
                        ).result()
                        if dec is not None and dec.should_save_anchor:
                            saved = arm_actor_client.save_state(f"{arm}-anchor-s{step}").result().path
                            gate.record_anchor(step=step, path=saved)
                    adapter.report_pytrio_step(step_metrics, optim_res, step=step)
                    recorder.record(
                        step=step,
                        learning_rate=adapter.current_adam_params().learning_rate,
                        metrics=step_metrics,
                        decision=dec,
                    )
                else:
                    step_metrics["actor/loss"] = 0.0
                    step_metrics["actor/kl"] = 0.0

                if args.mid_eval_every > 0 and step % args.mid_eval_every == 0 and step < args.actor_steps:
                    mid_sampler = arm_actor_client.save_weights_and_get_sampling_client()
                    mid_p1, mid_lstats, _ = _evaluate_heldout_detailed(
                        pytrio_types,
                        mid_sampler,
                        actor_tok,
                        eval_probs,
                        dataset=args.dataset,
                        max_tokens=args.max_tokens,
                        eval_k=args.eval_k,
                    )
                    step_metrics["eval/heldout_pass1"] = mid_p1
                    step_metrics["eval/truncation_rate"] = mid_lstats["truncation_rate"]
                    step_metrics["eval/mean_response_tokens"] = mid_lstats["mean_response_tokens"]
                    mid_evals.append({"step": step, "heldout_pass1": round(mid_p1, 4), **mid_lstats})
                    print(
                        f"[{arm} Mid-Eval Step {step}] heldout_pass1={mid_p1:.4f} "
                        f"(mean_toks={mid_lstats['mean_response_tokens']:.1f}, "
                        f"trunc={mid_lstats['truncation_rate'] * 100:.1f}%)",
                        flush=True,
                    )

                step_logs.append({"step": step, **step_metrics})
                if swanlab_mod is not None:
                    swanlab_mod.log(step_metrics, step=step)
                print(
                    f"[{arm} Step {step}/{args.actor_steps}] pass={pass_rate:.3f} "
                    f"loss={step_metrics.get('actor/loss', 0.0):.4f} kl={step_metrics.get('actor/kl', 0.0):.4f} "
                    f"lr={adapter.current_adam_params().learning_rate:.2e} active={len(actor_datums)} "
                    f"toks={len_stats['mean_response_tokens']:.0f} trunc={len_stats['truncation_rate'] * 100:.1f}%",
                    flush=True,
                )

            adapter.finish()

        final_sampler = arm_actor_client.save_weights_and_get_sampling_client()
        final_pass1, final_eval_len_stats, final_eval_records = _evaluate_heldout_detailed(
            pytrio_types,
            final_sampler,
            actor_tok,
            eval_probs,
            dataset=args.dataset,
            max_tokens=args.max_tokens,
            eval_k=args.eval_k,
        )
        if args.save_eval_dir:
            eval_out_dir = Path(args.save_eval_dir)
            eval_out_dir.mkdir(parents=True, exist_ok=True)
            (eval_out_dir / f"{arm}_eval.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in final_eval_records) + "\n",
                encoding="utf-8",
            )
        final_ood_pass1 = {
            od: _evaluate_heldout(pytrio_types, final_sampler, actor_tok, probs, dataset=od, max_tokens=args.max_tokens)
            for od, probs in ood_eval_sets.items()
        }
        train_len_stats = compute_rollout_length_stats(all_step_lengths, max_tokens=args.max_tokens)
        arm_s = round(perf_counter() - t_arm, 2)
        if swanlab_mod is not None:
            final_log = {
                "eval/heldout_pass1": final_pass1,
                "eval/truncation_rate": final_eval_len_stats["truncation_rate"],
                "eval/mean_response_tokens": final_eval_len_stats["mean_response_tokens"],
                "system/wall_clock_s": arm_s,
            }
            for od, val in final_ood_pass1.items():
                final_log[f"eval/ood_{od}_pass1"] = val
            swanlab_mod.log(final_log, step=args.actor_steps)
            swanlab_mod.finish()

        arm_results[arm] = {
            "base_heldout_pass1": round(base_eval_pass1, 4),
            "mid_evals": mid_evals,
            "final_heldout_pass1": round(final_pass1, 4),
            "gain_pct_pts": round((final_pass1 - base_eval_pass1) * 100.0, 2),
            "ood_base_pass1": {k: round(v, 4) for k, v in base_ood_pass1.items()},
            "ood_final_pass1": {k: round(v, 4) for k, v in final_ood_pass1.items()},
            "non_empty_steps": f"{non_empty_steps}/{args.actor_steps}",
            "effective_rollout_ratio": round(effective_rollouts / max(1, total_rollouts), 4),
            "train_length_stats": train_len_stats,
            "eval_length_stats": final_eval_len_stats,
            "wall_clock_s": arm_s,
            "swanlab_url": run_url,
        }

    report = {
        "actor_model": args.actor_model,
        "critic_model": args.critic_model,
        "dataset": args.dataset,
        "max_tokens": args.max_tokens,
        "base_eval_length_stats": base_eval_len_stats,
        "hard_pool_screening": hard_pool_stats,
        "stage1_critic": {
            "init_scaling": init_scaling,
            "post_scaling": post_scaling,
            "init_bce_k0": round(init_bce_k0, 4),
            "init_bce_k": round(init_bce_k, 4),
            "post_bce_k0": round(post_bce_k0, 4),
            "post_bce_k": round(post_bce_k, 4),
            "post_brier_k": round(post_brier_k, 4),
            "critic_anchor": pretrained_critic_anchor,
            "counterfactual_diagnostic": cf_diag,
            "wall_clock_s": stage1_s,
        },
        "stage2_arms": arm_results,
    }
    print("\n=== ICVL Qwen4-35B-A3B EXPERIMENT SUMMARY ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
