"""Unit & autograd smoke tests for ICVL (arXiv:2611.35388) on PyTRIO + WeTrain."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")
from examples.pytrio_icvl.icvl_core import (  # noqa: E402
    CriticCalibrationGate,
    TrajectoryRecord,
    build_two_fold_privileged_pairs,
    compute_gated_hybrid_advantages,
    compute_token_level_gae,
    locate_counterfactual_error_step,
    make_icvl_bce_loss_fn,
    make_token_level_ppo_loss_fn,
    normalize_token_advantages,
)


def test_two_fold_privileged_pairs_strictly_prevent_leakage_and_share_prefix() -> None:
    group = [
        TrajectoryRecord(
            prompt_id="p0",
            traj_id=f"t{i}",
            prompt_text="Solve 2x + 3 = 11.",
            response_text=f"Step 1: 2x = {8 if i % 2 == 0 else 14}. Answer: \\boxed{{{4 if i % 2 == 0 else 7}}}",
            response_token_ids=[10, 11, 12],
            sampling_logprobs=[-0.5, -0.4, -0.3],
            reward=1.0 if i % 2 == 0 else 0.0,
        )
        for i in range(8)
    ]

    pairs = build_two_fold_privileged_pairs(group, max_refs=4)
    assert len(pairs) == 8

    fold0_prefixes = set()
    fold1_prefixes = set()
    for pair in pairs:
        # Strict leakage guard: target traj_id must NEVER appear in its own references
        assert pair.target.traj_id not in pair.reference_ids
        assert pair.num_refs == 4
        if pair.fold_id == 0:
            fold0_prefixes.add(pair.context_prefix)
        else:
            fold1_prefixes.add(pair.context_prefix)

    # Prefix KV-cache sharing invariant: all targets in the same fold share ONE identical prefix
    assert len(fold0_prefixes) == 1
    assert len(fold1_prefixes) == 1

    # k=0 ablation check
    pairs_k0 = build_two_fold_privileged_pairs(group, max_refs=0)
    assert all(p.num_refs == 0 and p.reference_ids == [] for p in pairs_k0)


def test_icvl_bce_loss_autograd_gradient_direction_and_stability() -> None:
    # Sequence 0: reward=1.0, low initial prob -> gradient should push logprob UP (negative grad)
    # Sequence 1: reward=0.0, high initial prob -> gradient should push logprob DOWN (positive grad)
    lp_pos = torch.tensor([-2.0, -1.5, -1.2, -1.0], requires_grad=True)  # 1 prefix + 3 response tokens
    lp_neg = torch.tensor([-2.0, -0.2, -0.3, -0.1], requires_grad=True)

    loss_fn = make_icvl_bce_loss_fn([(3, 1.0), (3, 0.0)])
    loss, metrics = loss_fn(["d0", "d1"], [lp_pos, lp_neg])
    assert math.isfinite(float(loss.item()))
    assert metrics["icvl/eval_tokens"] == 6.0

    loss.backward()
    assert lp_pos.grad is not None and lp_neg.grad is not None
    # Prefix token (index 0) MUST have zero gradient
    assert float(lp_pos.grad[0].item()) == 0.0
    assert float(lp_neg.grad[0].item()) == 0.0
    # Positive trajectory response gradients < 0 (increase log p(y+)); negative > 0 (decrease log p(y+))
    assert (lp_pos.grad[1:] < 0).all()
    assert (lp_neg.grad[1:] > 0).all()


def test_token_level_gae_identities_for_td0_and_mc1() -> None:
    values = [0.5, 0.6, 0.2, 0.1]
    # lambda = 0.0 -> pure 1-step TD: delta_t = V(s_{t+1}) - V(s_t), terminal = R - V(s_{T-1})
    adv_td0 = compute_token_level_gae(values, terminal_reward=0.0, gamma=1.0, lam=0.0)
    assert adv_td0 == pytest.approx([0.1, -0.4, -0.1, -0.1], abs=1e-9)

    # lambda = 1.0, gamma = 1.0 -> exact Monte-Carlo advantage R - V(s_t)
    adv_mc = compute_token_level_gae(values, terminal_reward=1.0, gamma=1.0, lam=1.0)
    assert adv_mc == pytest.approx([0.5, 0.4, 0.8, 0.9], abs=1e-9)

    # Counterfactual error localization picks step 2 (0.6 -> 0.2, drop = -0.4)
    err_step, min_delta = locate_counterfactual_error_step(values)
    assert err_step == 2
    assert abs(min_delta - (-0.4)) < 1e-9


def test_token_level_ppo_loss_autograd_with_normalized_icvl_advantages() -> None:
    advs = normalize_token_advantages([[0.1, -0.4, -0.1], [0.2, 0.5, 0.3]])
    loss_fn = make_token_level_ppo_loss_fn(
        completion_lens=[3, 3],
        sampling_logprobs=[[-0.5, -0.6, -0.4], [-0.3, -0.4, -0.2]],
        token_advantages=advs,
    )
    lp0 = torch.tensor([-1.0, -0.5, -0.6, -0.4], requires_grad=True)
    lp1 = torch.tensor([-1.0, -0.3, -0.4, -0.2], requires_grad=True)
    loss, metrics = loss_fn(["d0", "d1"], [lp0, lp1])
    loss.backward()
    assert math.isfinite(float(loss.item()))
    assert metrics["actor/train_tokens"] == 6.0
    assert lp0.grad is not None and float(lp0.grad[0].item()) == 0.0
    assert lp1.grad is not None and float(lp1.grad[0].item()) == 0.0


def test_critic_calibration_gate_and_gated_hybrid_advantages() -> None:
    gate = CriticCalibrationGate(max_val_brier=0.22, min_value_separation=0.12, max_alpha=0.50)

    # Uncalibrated critic (like small-sample Stage 1) -> alpha clamped to 0.0
    bad = gate.evaluate(val_brier=0.32, val_separation=0.03)
    assert bad.critic_calibrated is False and bad.alpha == 0.0

    # Well-calibrated critic -> alpha > 0 within max_alpha
    good = gate.evaluate(val_brier=0.14, val_separation=0.35)
    assert good.critic_calibrated is True and 0.0 < good.alpha <= 0.50

    # Hybrid advantages with alpha=0.0 preserve sequence sign & focus on high-surprisal pivot tokens
    hybrid_safe = compute_gated_hybrid_advantages(
        grpo_seq_advantages=[1.0, -1.0],
        icvl_token_advantages=[[-5.0, -5.0, -5.0], [5.0, 5.0, 5.0]],  # noisy/inverted critic ignored!
        sampling_logprobs=[[-0.1, -2.5, -0.1], [-0.1, -2.5, -0.1]],
        alpha=0.0,
        surprisal_beta=0.25,
    )
    # Token 1 (highest surprisal -(-2.5)=2.5) gets higher magnitude than low-surprisal tokens, same sign
    assert all(a > 0 for a in hybrid_safe[0])
    assert hybrid_safe[0][1] > hybrid_safe[0][0]
    assert sum(hybrid_safe[0]) / 3 == pytest.approx(1.0, abs=1e-6)
    assert all(a < 0 for a in hybrid_safe[1])
    assert abs(hybrid_safe[1][1]) > abs(hybrid_safe[1][0])


def test_select_golden_zone_problems_and_rollout_length_stats() -> None:
    from examples.pytrio_icvl.train_icvl_qwen4_35b import (
        compute_rollout_length_stats,
        select_golden_zone_problems,
    )

    problems = [{"id": f"p{i}", "question": f"q{i}"} for i in range(6)]
    pass_rates = {
        "p0": 0.0,  # all-0 impossible
        "p1": 0.25,  # golden
        "p2": 0.50,  # golden
        "p3": 0.75,  # golden
        "p4": 1.0,  # all-1 trivial
        "p5": 0.90,  # mixed but outside [0.15, 0.85]
    }
    selected, stats = select_golden_zone_problems(problems, pass_rates, min_pass=0.15, max_pass=0.85)
    assert [p["id"] for p in selected] == ["p1", "p2", "p3"]
    assert stats["total_screened"] == 6
    assert stats["all_zero_count"] == 1
    assert stats["all_one_count"] == 1
    assert stats["golden_zone_count"] == 3
    assert stats["fallback_used"] is False

    # Fallback to mixed_any when strict golden zone is empty
    fb_selected, fb_stats = select_golden_zone_problems(
        [{"id": "a"}, {"id": "b"}, {"id": "c"}],
        {"a": 0.0, "b": 0.95, "c": 1.0},
        min_pass=0.20,
        max_pass=0.80,
    )
    assert [p["id"] for p in fb_selected] == ["b"]
    assert fb_stats["fallback_used"] is True

    # Length & truncation stats
    lstats = compute_rollout_length_stats([200, 512, 1022, 1024], max_tokens=1024)
    assert lstats["mean_response_tokens"] == pytest.approx(689.5)
    assert lstats["max_response_tokens"] == 1024.0
    assert lstats["truncation_rate"] == pytest.approx(0.5)


def test_compute_paper_stats_bootstrap_and_exact_mcnemar() -> None:
    from scripts.compute_paper_stats import compare_eval_runs, exact_mcnemar_pvalue, format_latex_row

    # 8 candidate-only wins, 0 baseline-only wins -> exact binomial 2 * 0.5^8 = 1/128 = 0.0078125
    assert exact_mcnemar_pvalue(0, 8) == pytest.approx(2.0 * (0.5**8), abs=1e-9)
    assert exact_mcnemar_pvalue(0, 0) == 1.0

    base = {
        f"p{i}": {
            "problem_id": f"p{i}",
            "pass_rate": 0.0 if i < 6 else 1.0,
            "mean_tokens": 600.0,
            "truncation_rate": 0.2,
        }
        for i in range(10)
    }
    cand = {
        f"p{i}": {"problem_id": f"p{i}", "pass_rate": 1.0, "mean_tokens": 450.0, "truncation_rate": 0.0}
        for i in range(10)
    }
    stats = compare_eval_runs(base, cand, n_resamples=2000, seed=42)
    assert stats["n_paired_problems"] == 10
    assert stats["pass_rate"]["diff_pct_pts"] == pytest.approx(60.0)
    assert stats["pass_rate"]["mcnemar_b_only"] == 0
    assert stats["pass_rate"]["mcnemar_c_only"] == 6
    assert stats["pass_rate"]["mcnemar_exact_p"] == pytest.approx(2.0 * (0.5**6), abs=1e-6)
    assert stats["mean_tokens"]["diff"] == pytest.approx(-150.0)
    row = format_latex_row("GRPO", "WeTrain", stats)
    assert "WeTrain vs. GRPO" in row and "+60.00 pp" in row
