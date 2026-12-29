"""Unit tests for AdaptiveKLLRController (scale-invariant RLVR trust region)."""

from __future__ import annotations

import pytest

from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy
from wetrain.orchestration import AdaptiveKLLRController, RLVRCurriculumController, TrustRegionConfig


def test_pre_commit_for_rlvr_preset() -> None:
    policy = PreCommitGatePolicy.for_rlvr()
    assert policy.reject_non_finite is True
    assert policy.max_loss_ratio is None
    assert policy.kl_metric == "kl"
    assert policy.max_kl is None

    gate = PreCommitGate(policy)
    # Zero-centered oscillating pg_loss must NOT trigger false positives.
    assert gate.evaluate(step=1, metrics={"loss": 0.002, "kl": 0.04}).commit is True
    assert gate.evaluate(step=2, metrics={"loss": 0.080, "kl": 0.12}).commit is True
    # Transient NaN must be rejected immediately.
    bad = gate.evaluate(step=3, metrics={"loss": float("nan"), "kl": 0.05})
    assert bad.commit is False
    # RLVRCurriculumController is cleanly exported from orchestration.
    assert RLVRCurriculumController().min_group_size >= 2


def test_calibrates_scale_relative_kl_for_15b_regime() -> None:
    # Mimics Qwen2.5-1.5B-Instruct KL (~0.006-0.008 early, spike to 0.030).
    ctrl = AdaptiveKLLRController(
        TrustRegionConfig(
            base_lr=5e-6,
            base_kl_coef=0.01,
            warmup_steps=3,
            soft_kl_multiplier=2.0,
            hard_kl_multiplier=3.5,
            min_soft_kl=0.012,
            min_hard_kl=0.025,
        )
    )
    assert ctrl.step(step=1, kl=0.0, mean_tokens=240.0).action == "warmup"  # zero skipped
    assert ctrl.step(step=2, kl=0.006, mean_tokens=240.0).action == "warmup"
    assert ctrl.step(step=3, kl=0.007, mean_tokens=240.0).action == "warmup"
    assert not ctrl.calibrated
    assert ctrl.step(step=4, kl=0.008, mean_tokens=240.0).action == "warmup"
    assert ctrl.calibrated
    # Calibrated baseline KL = 0.007 -> soft=0.014, hard=0.025 (floor).
    assert ctrl.soft_kl_threshold == pytest.approx(0.014, rel=1e-6)
    assert ctrl.hard_kl_threshold == pytest.approx(0.025, rel=1e-6)

    d_damp = ctrl.step(step=5, kl=0.018, mean_tokens=235.0)
    assert d_damp.action == "damp"
    assert not d_damp.should_rollback
    assert d_damp.lr < 5e-6
    assert d_damp.kl_coef > 0.01

    d_rb = ctrl.step(step=6, kl=0.030, mean_tokens=230.0)
    assert d_rb.action == "rollback"
    assert d_rb.should_rollback
    assert d_rb.lr < d_damp.lr
    assert d_rb.kl_coef > d_damp.kl_coef


def test_cot_length_collapse_triggers_damp_even_when_kl_is_low() -> None:
    ctrl = AdaptiveKLLRController(
        TrustRegionConfig(
            base_lr=5e-6,
            base_kl_coef=0.01,
            warmup_steps=2,
            enable_length_guard=True,
            min_length_ratio=0.78,
        )
    )
    ctrl.step(step=1, kl=0.005, mean_tokens=250.0)
    ctrl.step(step=2, kl=0.006, mean_tokens=250.0)
    # KL is tiny (0.007), but response length collapsed from 250 -> 170 (< 195).
    dec = ctrl.step(step=3, kl=0.007, mean_tokens=170.0)
    assert dec.action == "damp"
    assert not dec.should_rollback
    assert any("cot_length_collapse" in t for t in dec.triggers)


def test_relaxes_when_safely_inside_trust_region() -> None:
    ctrl = AdaptiveKLLRController(
        TrustRegionConfig(base_lr=1e-5, base_kl_coef=0.01, warmup_steps=2, min_soft_kl=0.012)
    )
    ctrl.step(step=1, kl=0.02, mean_tokens=220.0)
    ctrl.step(step=2, kl=0.02, mean_tokens=220.0)
    d1 = ctrl.step(step=3, kl=0.05, mean_tokens=215.0)
    assert d1.action == "damp"
    d2 = ctrl.step(step=4, kl=0.01, mean_tokens=215.0)
    assert d2.action == "relax"
    assert d2.lr > d1.lr
    assert d2.kl_coef < d1.kl_coef


def test_verl_adapter_evaluate_trust_region_updates_lr() -> None:
    from wetrain.core.experiment import Experiment
    from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy
    from wetrain.integrations.verl import build_verl_adapter

    lr_state = {"lr": 1e-5}
    exp = Experiment(name="verl_tr_unit").optimizer("adamw", learning_rate=1e-5)
    ctrl = AdaptiveKLLRController(
        TrustRegionConfig(base_lr=1e-5, base_kl_coef=0.01, warmup_steps=2, min_soft_kl=0.012)
    )
    adapter = build_verl_adapter(
        exp.bridge(),
        lr_getter=lambda: lr_state["lr"],
        lr_setter=lambda v: lr_state.__setitem__("lr", v),
        pre_commit_gate=PreCommitGate(PreCommitGatePolicy.for_rlvr()),
        trust_region=ctrl,
    )
    assert adapter.evaluate_trust_region({"actor/kl_loss": 0.02, "response_length/mean": 240.0}, step=1).action == "warmup"
    assert adapter.evaluate_trust_region({"actor/kl_loss": 0.02, "response_length/mean": 240.0}, step=2).action == "warmup"
    dec = adapter.evaluate_trust_region({"actor/kl_loss": 0.06, "response_length/mean": 240.0}, step=3)
    assert dec is not None and dec.action == "damp"
    assert lr_state["lr"] < 1e-5
    assert adapter.last_trust_region_decision is dec
