"""Core primitives for Token-Level Credit Assignment via In-Context Value Learning (ICVL).

Implements the key algorithmic & systems mechanisms from arXiv:2611.35388 on
top of PyTRIO / Tinker-compatible token-logprob APIs:

1. **Leakage-Free 2-Fold Cross-Conditioning (Shared Prefix KV Cache)**:
   Splits the ``G`` rollouts sampled for a single prompt (Iso-Rollout Control)
   into Fold A and Fold B. Fold A forms one shared privileged context prefix
   ``I_A`` used to evaluate all targets in Fold B (and vice versa), ensuring:
   - zero extra rollouts beyond GRPO's ``G`` samples,
   - strict non-leakage (target trajectory never appears in its own context),
   - shared prefix KV-cache reuse across all targets in each fold.
2. **Value-Head-Free Token-Level BCE Critic via Anchor-Token Logprob**:
   At every target response token position ``t``, replacing ``target_tokens[t]``
   with a fixed binary anchor token ``y_pos`` (e.g. ``"1"``) while keeping the
   causal input prefix ``(I, prompt, a_1..a_t)`` intact yields
   ``p_t = exp(logprob_t) = V_phi(s_t | I) in (0, 1)`` directly from PyTRIO's
   native ``forward`` / ``forward_backward_custom`` without any extra value head.
3. **Token-Level GAE(lambda) including Pure 1-Step TD (lambda = 0.0)**:
   Computes exact token-level advantages ``A_t`` from ``V(s_t | I)`` and terminal
   binary reward ``R in {0, 1}`` for ``lambda in [0.0, 1.0]``.
4. **Counterfactual Error-Step Localization Diagnostic**:
   Locates the sharpest negative TD drop ``Delta V_t = V(s_{t+1}) - V(s_t)`` to
   measure zero-shot PRM-level fault localization without step annotations.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(slots=True)
class TrajectoryRecord:
    """One sampled rollout trajectory for a single prompt."""

    prompt_id: str
    traj_id: str
    prompt_text: str
    response_text: str
    response_token_ids: list[int]
    sampling_logprobs: list[float]
    reward: float  # binary {0.0, 1.0}


@dataclass(slots=True)
class PrivilegedEvalPair:
    """Target trajectory paired with its leakage-free privileged context prefix."""

    target: TrajectoryRecord
    fold_id: int  # 0 or 1
    reference_ids: list[str]
    context_prefix: str
    num_refs: int
    ref_mean_reward: float


def format_privileged_context(
    prompt_text: str,
    references: Sequence[TrajectoryRecord],
    *,
    max_ref_chars: int = 360,
) -> str:
    """Render ``k`` sibling trajectories and their verified outcomes as a shared prefix."""
    header = f"You are an In-Context Value Critic for mathematical reasoning.\nProblem:\n{prompt_text.strip()}\n\n"
    if not references:
        return (
            header
            + "No sibling reference attempts provided.\n"
            + "Evaluate the probability that the following target attempt reaches the correct final answer.\n"
            + "Target Attempt:\n"
        )

    mean_r = sum(r.reward for r in references) / len(references)
    lines = [
        header,
        f"Reference Sibling Attempts (k={len(references)}, Empirical Pass Rate={mean_r:.2f}):\n",
    ]
    for idx, ref in enumerate(references, start=1):
        snippet = ref.response_text.strip().replace("\n", " ")
        if len(snippet) > max_ref_chars:
            half = max_ref_chars // 2
            snippet = snippet[:half] + " ... " + snippet[-half:]
        verdict = "CORRECT (1)" if ref.reward >= 0.5 else "INCORRECT (0)"
        lines.append(f"[Ref {idx} | Outcome: {verdict}] {snippet}\n")

    lines.append(
        "\nNow inspect the Target Attempt below token by token and predict whether it will succeed.\nTarget Attempt:\n"
    )
    return "".join(lines)


def build_two_fold_privileged_pairs(
    group: Sequence[TrajectoryRecord],
    *,
    max_refs: int = 4,
    max_ref_chars: int = 360,
) -> list[PrivilegedEvalPair]:
    """Build strictly leakage-free 2-Fold cross-conditioned pairs for one prompt group.

    When ``max_refs == 0``, builds unconditioned (``k = 0``) ablation pairs.
    """
    if not group:
        return []

    n = len(group)
    if max_refs <= 0 or n < 2:
        prompt_text = group[0].prompt_text
        empty_ctx = format_privileged_context(prompt_text, [], max_ref_chars=max_ref_chars)
        return [
            PrivilegedEvalPair(
                target=traj,
                fold_id=0,
                reference_ids=[],
                context_prefix=empty_ctx,
                num_refs=0,
                ref_mean_reward=0.5,
            )
            for traj in group
        ]

    mid = n // 2
    fold_a = list(group[:mid])
    fold_b = list(group[mid:])
    prompt_text = group[0].prompt_text

    # Select balanced positive/negative references inside each fold when possible.
    def _select_refs(pool: list[TrajectoryRecord]) -> list[TrajectoryRecord]:
        if len(pool) <= max_refs:
            return pool
        pos = [r for r in pool if r.reward >= 0.5]
        neg = [r for r in pool if r.reward < 0.5]
        chosen: list[TrajectoryRecord] = []
        pi = ni = 0
        while len(chosen) < max_refs and (pi < len(pos) or ni < len(neg)):
            if pi < len(pos):
                chosen.append(pos[pi])
                pi += 1
            if len(chosen) < max_refs and ni < len(neg):
                chosen.append(neg[ni])
                ni += 1
        return chosen

    refs_for_b = _select_refs(fold_a)
    refs_for_a = _select_refs(fold_b)

    ctx_for_b = format_privileged_context(prompt_text, refs_for_b, max_ref_chars=max_ref_chars)
    ctx_for_a = format_privileged_context(prompt_text, refs_for_a, max_ref_chars=max_ref_chars)

    ref_ids_for_b = [r.traj_id for r in refs_for_b]
    ref_ids_for_a = [r.traj_id for r in refs_for_a]
    mean_b = sum(r.reward for r in refs_for_b) / max(1, len(refs_for_b))
    mean_a = sum(r.reward for r in refs_for_a) / max(1, len(refs_for_a))

    pairs: list[PrivilegedEvalPair] = []
    for traj in fold_a:
        if traj.traj_id in ref_ids_for_a:
            raise AssertionError(f"ICVL leakage detected: {traj.traj_id} in its own context")
        pairs.append(
            PrivilegedEvalPair(
                target=traj,
                fold_id=0,
                reference_ids=list(ref_ids_for_a),
                context_prefix=ctx_for_a,
                num_refs=len(refs_for_a),
                ref_mean_reward=mean_a,
            )
        )
    for traj in fold_b:
        if traj.traj_id in ref_ids_for_b:
            raise AssertionError(f"ICVL leakage detected: {traj.traj_id} in its own context")
        pairs.append(
            PrivilegedEvalPair(
                target=traj,
                fold_id=1,
                reference_ids=list(ref_ids_for_b),
                context_prefix=ctx_for_b,
                num_refs=len(refs_for_b),
                ref_mean_reward=mean_b,
            )
        )
    return pairs


def _log1mexp(log_p: torch.Tensor) -> torch.Tensor:
    """Numerically stable ``log(1 - exp(log_p))`` for ``log_p < 0``."""
    clamped = log_p.clamp(max=-1e-6)
    # Split at -ln(2) for optimal floating-point accuracy.
    half = -0.6931471805599453
    return torch.where(
        clamped < half,
        torch.log1p((-torch.exp(clamped)).clamp(min=-1.0 + 1e-7)),
        torch.log((-torch.expm1(clamped)).clamp(min=1e-7)),
    )


def make_icvl_bce_loss_fn(
    targets: Sequence[tuple[int, float]],
) -> Callable[[list[Any], list[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]]:
    """Token-level Binary Cross-Entropy loss for ICVL Critic pretraining.

    Args:
        targets: Sequence of ``(completion_len, binary_reward)`` aligned with ``data``.
            Only the last ``completion_len`` positions of ``logprobs[i]`` (the
            target trajectory tokens) contribute to the BCE loss; all prefix and
            privileged-context tokens have zero weight.
    """
    if not targets:
        raise ValueError("ICVL BCE loss requires at least one target sequence")

    def loss_fn(data: list[Any], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        if len(data) != len(targets) or len(logprobs) != len(targets):
            raise ValueError("ICVL BCE batch/target length mismatch")

        bce_terms: list[torch.Tensor] = []
        brier_terms: list[torch.Tensor] = []
        total_tokens = 0
        pos_prob_sum = 0.0
        neg_prob_sum = 0.0
        pos_tokens = 0
        neg_tokens = 0

        for idx, (comp_len, reward) in enumerate(targets):
            if comp_len <= 0:
                continue
            lp_resp = logprobs[idx][-comp_len:].clamp(min=-20.0, max=-1e-6)
            r_val = float(reward)
            if r_val >= 0.5:
                token_bce = -lp_resp
            else:
                token_bce = -_log1mexp(lp_resp)
            bce_terms.append(token_bce)

            with torch.no_grad():
                probs = torch.exp(lp_resp)
                brier_terms.append((probs - r_val) ** 2)
                total_tokens += comp_len
                if r_val >= 0.5:
                    pos_prob_sum += float(probs.sum().item())
                    pos_tokens += comp_len
                else:
                    neg_prob_sum += float(probs.sum().item())
                    neg_tokens += comp_len

        all_bce = torch.cat(bce_terms, dim=0)
        loss = all_bce.mean()
        with torch.no_grad():
            brier = float(torch.cat(brier_terms, dim=0).mean().item())
            metrics = {
                "icvl/bce_loss": float(loss.detach().item()),
                "icvl/brier_score": brier,
                "icvl/mean_v_pos": (pos_prob_sum / pos_tokens) if pos_tokens else 0.0,
                "icvl/mean_v_neg": (neg_prob_sum / neg_tokens) if neg_tokens else 0.0,
                "icvl/value_separation": (
                    ((pos_prob_sum / pos_tokens) if pos_tokens else 0.0)
                    - ((neg_prob_sum / neg_tokens) if neg_tokens else 0.0)
                ),
                "icvl/eval_tokens": float(total_tokens),
            }
        return loss, metrics

    return loss_fn


def compute_token_level_gae(
    values: Sequence[float],
    *,
    terminal_reward: float,
    gamma: float = 1.0,
    lam: float = 0.0,
) -> list[float]:
    """Compute token-level GAE advantages from state values ``V(s_0..s_{T-1})``.

    Terminal state value is anchored at ``terminal_reward``:
    - For ``t < T - 1``: ``delta_t = gamma * V(s_{t+1}) - V(s_t)``
    - For ``t == T - 1``: ``delta_{T-1} = terminal_reward - V(s_{T-1})``
    - ``A_t = delta_t + gamma * lam * A_{t+1}``

    Special cases:
    - ``lam == 0.0``: pure 1-step TD advantage ``A_t = delta_t``.
    - ``lam == 1.0, gamma == 1.0``: exact Monte-Carlo advantage ``A_t = R - V(s_t)``.
    """
    t_len = len(values)
    if t_len == 0:
        return []
    advs = [0.0] * t_len
    running = 0.0
    for t in range(t_len - 1, -1, -1):
        v_t = float(values[t])
        if t == t_len - 1:
            delta = float(terminal_reward) - v_t
        else:
            delta = float(gamma) * float(values[t + 1]) - v_t
        running = delta + float(gamma) * float(lam) * running
        advs[t] = running
    return advs


def normalize_token_advantages(adv_lists: Sequence[Sequence[float]], eps: float = 1e-6) -> list[list[float]]:
    """Zero-mean unit-variance normalization across all active response tokens in a batch."""
    flat = [float(a) for seq in adv_lists for a in seq]
    if not flat:
        return [[] for _ in adv_lists]
    mean = sum(flat) / len(flat)
    var = sum((x - mean) ** 2 for x in flat) / len(flat)
    std = (var**0.5) + eps
    return [[(float(a) - mean) / std for a in seq] for seq in adv_lists]


def make_token_level_ppo_loss_fn(
    completion_lens: Sequence[int],
    sampling_logprobs: Sequence[Sequence[float]],
    token_advantages: Sequence[Sequence[float]],
    *,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> Callable[[list[Any], list[torch.Tensor]], tuple[torch.Tensor, dict[str, float]]]:
    """Token-level PPO/DAPO clipped surrogate objective accepting per-token ``A_t``."""
    old_lp_tensors = [torch.as_tensor(lp, dtype=torch.float32) for lp in sampling_logprobs]
    adv_tensors = [torch.as_tensor(adv, dtype=torch.float32) for adv in token_advantages]

    def loss_fn(data: list[Any], logprobs: list[torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        if len(data) != len(completion_lens) or len(logprobs) != len(completion_lens):
            raise ValueError("Token-level PPO batch/metadata mismatch")

        objectives: list[torch.Tensor] = []
        total_tokens = 0
        clipped_tokens = 0
        approx_kl_sum = 0.0

        for idx, comp_len in enumerate(completion_lens):
            if comp_len <= 0:
                continue
            cur_lp = logprobs[idx][-comp_len:]
            old_lp = old_lp_tensors[idx].to(device=cur_lp.device, dtype=cur_lp.dtype)
            adv = adv_tensors[idx].to(device=cur_lp.device, dtype=cur_lp.dtype)
            if cur_lp.shape != old_lp.shape or cur_lp.shape != adv.shape:
                raise ValueError(
                    f"Shape mismatch at idx={idx}: cur={cur_lp.shape}, old={old_lp.shape}, adv={adv.shape}"
                )

            log_ratio = (cur_lp - old_lp).clamp(-20.0, 20.0)
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(ratio, 1.0 - eps_low, 1.0 + eps_high)
            obj = torch.minimum(ratio * adv, clipped_ratio * adv)
            objectives.append(obj)

            with torch.no_grad():
                total_tokens += comp_len
                clipped_tokens += int(((ratio < (1.0 - eps_low)) | (ratio > (1.0 + eps_high))).sum().item())
                approx_kl_sum += float(((ratio - 1.0) - log_ratio).sum().item())

        all_obj = torch.cat(objectives, dim=0)
        loss = -all_obj.mean()
        denom = max(1, total_tokens)
        metrics = {
            "actor/loss": float(loss.detach().item()),
            "actor/kl": approx_kl_sum / denom,
            "actor/clip_fraction": clipped_tokens / denom,
            "actor/train_tokens": float(total_tokens),
        }
        return loss, metrics

    return loss_fn


def locate_counterfactual_error_step(step_values: Sequence[float]) -> tuple[int, float]:
    """Identify the step index with the sharpest negative TD drop ``V(s_{t+1}) - V(s_t)``.

    Returns ``(predicted_error_step_idx, min_delta_v)`` where index ``t``
    corresponds to the transition from step ``t`` into step ``t+1`` (i.e. step
    ``t+1`` caused the sharpest value drop).
    """
    if len(step_values) < 2:
        return 0, 0.0
    deltas = [float(step_values[i + 1]) - float(step_values[i]) for i in range(len(step_values) - 1)]
    min_idx = min(range(len(deltas)), key=lambda i: deltas[i])
    return min_idx + 1, deltas[min_idx]


@dataclass(slots=True)
class CalibrationGateDecision:
    """WeTrain Critic Calibration Gate decision controlling ICVL residual weight ``alpha``."""

    alpha: float
    critic_calibrated: bool
    val_brier: float
    val_separation: float
    reason: str


class CriticCalibrationGate:
    """WeTrain safety gate preventing uncalibrated critics from poisoning Actor RL updates.

    Evaluates held-out critic calibration (``val_brier`` and positive/negative
    ``val_separation``). Only when the critic beats random guessing with clear
    class separation does the gate unlock ``alpha > 0`` for residual ICVL
    token-level blending; otherwise ``alpha = 0.0`` falls back safely to
    unbiased GRPO / surprisal-focused advantages.
    """

    def __init__(
        self,
        *,
        max_val_brier: float = 0.22,
        min_value_separation: float = 0.12,
        max_alpha: float = 0.50,
    ) -> None:
        if not (0.0 < max_val_brier < 1.0):
            raise ValueError("max_val_brier must be in (0, 1)")
        if not (0.0 <= max_alpha <= 1.0):
            raise ValueError("max_alpha must be in [0, 1]")
        self.max_val_brier = float(max_val_brier)
        self.min_value_separation = float(min_value_separation)
        self.max_alpha = float(max_alpha)

    def evaluate(self, *, val_brier: float, val_separation: float) -> CalibrationGateDecision:
        if val_brier > self.max_val_brier or val_separation < self.min_value_separation:
            return CalibrationGateDecision(
                alpha=0.0,
                critic_calibrated=False,
                val_brier=float(val_brier),
                val_separation=float(val_separation),
                reason=(
                    f"critic_uncalibrated(brier={val_brier:.4f}>{self.max_val_brier:.2f} "
                    f"or sep={val_separation:.4f}<{self.min_value_separation:.2f}); "
                    "clamped alpha=0.0 to protect Actor"
                ),
            )
        # Smooth confidence score in (0, 1] scaled by Brier margin & separation
        brier_score = min(1.0, max(0.0, (self.max_val_brier - val_brier) / max(1e-6, self.max_val_brier)))
        sep_score = min(1.0, max(0.0, val_separation / max(1e-6, 0.5)))
        alpha = round(self.max_alpha * (0.5 * brier_score + 0.5 * sep_score), 4)
        return CalibrationGateDecision(
            alpha=alpha,
            critic_calibrated=True,
            val_brier=float(val_brier),
            val_separation=float(val_separation),
            reason=f"critic_calibrated(brier={val_brier:.4f}, sep={val_separation:.4f}) -> alpha={alpha:.4f}",
        )


def compute_gated_hybrid_advantages(
    *,
    grpo_seq_advantages: Sequence[float],
    icvl_token_advantages: Sequence[Sequence[float]],
    sampling_logprobs: Sequence[Sequence[float]],
    alpha: float,
    surprisal_beta: float = 0.25,
) -> list[list[float]]:
    """Combine unbiased GRPO + bounded surprisal focus + calibration-gated ICVL residual.

    - ``surprisal_beta`` modulates per-token credit around mean ``1.0`` using
      bounded standardized token surprisal (``-log p_old``), focusing updates on
      high-uncertainty decision pivots without flipping sequence advantage sign.
    - ``alpha`` (from :class:`CriticCalibrationGate`) blends normalized ICVL
      token advantages only when the critic passes held-out calibration checks.
    """
    norm_icvl = normalize_token_advantages(icvl_token_advantages) if alpha > 0.0 else None
    out: list[list[float]] = []
    for idx, seq_adv in enumerate(grpo_seq_advantages):
        lps = sampling_logprobs[idx]
        t_len = len(lps)
        if t_len == 0:
            out.append([])
            continue

        # Bounded, mean-1.0 surprisal modulation (strictly positive weights in [1-beta, 1+beta])
        if surprisal_beta > 0.0 and t_len > 1:
            surprisals = [max(0.0, -float(lp)) for lp in lps]
            mean_s = sum(surprisals) / t_len
            std_s = (sum((s - mean_s) ** 2 for s in surprisals) / t_len) ** 0.5 + 1e-6
            raw_weights = [1.0 + surprisal_beta * max(-1.0, min(1.0, (s - mean_s) / std_s)) for s in surprisals]
            w_mean = sum(raw_weights) / t_len
            weights = [w / max(1e-6, w_mean) for w in raw_weights]
        else:
            weights = [1.0] * t_len

        base_tok_adv = [float(seq_adv) * w for w in weights]
        if alpha > 0.0 and norm_icvl is not None and len(norm_icvl[idx]) == t_len:
            blended = [(1.0 - alpha) * base_tok_adv[t] + alpha * norm_icvl[idx][t] for t in range(t_len)]
            out.append(blended)
        else:
            out.append(base_tok_adv)
    return out


__all__ = [
    "CalibrationGateDecision",
    "CriticCalibrationGate",
    "PrivilegedEvalPair",
    "TrajectoryRecord",
    "build_two_fold_privileged_pairs",
    "compute_gated_hybrid_advantages",
    "compute_token_level_gae",
    "format_privileged_context",
    "locate_counterfactual_error_step",
    "make_icvl_bce_loss_fn",
    "make_token_level_ppo_loss_fn",
    "normalize_token_advantages",
]
