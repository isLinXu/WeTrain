"""Unit tests for custom preference optimization objectives (LN-KL-DPO / SimPO / IPO / CPO)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))

from pytrio_dpo.train_dpo_custom import (  # noqa: E402
    SUPPORTED_OBJECTIVES,
    make_ln_kl_dpo_loss_fn,
    make_preference_loss_fn,
    objective_requires_reference,
    run_local_smoke_test,
)


@pytest.mark.parametrize("objective", SUPPORTED_OBJECTIVES)
def test_builtin_local_smoke_test_passes_for_all_objectives(objective: str) -> None:
    kl_coef = 0.0 if objective in {"simpo", "cpo"} else 0.05
    beta = 2.0 if objective == "simpo" else 0.1
    result = run_local_smoke_test(objective=objective, dpo_beta=beta, kl_coef=kl_coef)
    assert result["passed"] is True
    assert result["loss"] > 0.0
    assert len(result["grad_norms"]) == 4
    assert all(g > 0.0 for g in result["grad_norms"])
    if objective in {"simpo", "cpo"} and kl_coef == 0.0:
        assert result["uses_reference"] is False
    else:
        assert result["uses_reference"] is True
        assert result["zero_drift_kl"] == pytest.approx(0.0, abs=1e-7)


def test_reference_requirement_switches_with_kl_coef() -> None:
    assert objective_requires_reference("ln_kl_dpo", 0.0) is True
    assert objective_requires_reference("ipo", 0.0) is True
    assert objective_requires_reference("simpo", 0.0) is False
    assert objective_requires_reference("simpo", 0.05) is True
    assert objective_requires_reference("cpo", 0.0) is False
    assert objective_requires_reference("cpo", 0.02) is True


def test_length_normalization_invariance() -> None:
    def _eval_with_len(comp_len: int) -> dict[str, float]:
        mask = np.array([0, 0] + [1] * comp_len, dtype=np.float32)
        ref = [-1.0] * (2 + comp_len)
        pi_w = torch.tensor([-1.0, -1.0] + [-0.8] * comp_len, dtype=torch.float32, requires_grad=True)
        pi_l = torch.tensor([-1.0, -1.0] + [-1.1] * comp_len, dtype=torch.float32, requires_grad=True)
        loss_fn = make_ln_kl_dpo_loss_fn(
            reference_logprobs=[ref, ref],
            response_masks=[mask, mask],
            dpo_beta=0.2,
            kl_coef=0.1,
        )
        _, metrics = loss_fn([object(), object()], [pi_w, pi_l])
        return metrics

    m_short = _eval_with_len(4)
    m_long = _eval_with_len(12)
    assert m_short["dpo/margin"] == pytest.approx(m_long["dpo/margin"], abs=1e-6)
    assert m_short["dpo/ln_dpo_loss"] == pytest.approx(m_long["dpo/ln_dpo_loss"], abs=1e-6)
    assert m_short["dpo/kl_penalty"] == pytest.approx(m_long["dpo/kl_penalty"], abs=1e-6)


def test_simpo_gamma_and_cpo_sft_weight_affect_loss_monotonically() -> None:
    mask = np.array([0, 1, 1, 1], dtype=np.float32)
    pi_w = torch.tensor([-1.0, -0.5, -0.5, -0.5], dtype=torch.float32, requires_grad=True)
    pi_l = torch.tensor([-1.0, -0.9, -0.9, -0.9], dtype=torch.float32, requires_grad=True)

    # Larger SimPO target margin gamma -> larger loss for same policy gap.
    loss_g0, _ = make_preference_loss_fn(
        objective="simpo", response_masks=[mask, mask], dpo_beta=2.0, kl_coef=0.0, simpo_gamma=0.2
    )([object(), object()], [pi_w, pi_l])
    loss_g1, _ = make_preference_loss_fn(
        objective="simpo", response_masks=[mask, mask], dpo_beta=2.0, kl_coef=0.0, simpo_gamma=1.0
    )([object(), object()], [pi_w, pi_l])
    assert float(loss_g1.item()) > float(loss_g0.item())

    # Larger CPO SFT weight -> larger loss when chosen NLL > 0.
    loss_c0, _ = make_preference_loss_fn(
        objective="cpo", response_masks=[mask, mask], dpo_beta=0.5, kl_coef=0.0, cpo_sft_weight=0.0
    )([object(), object()], [pi_w, pi_l])
    loss_c1, _ = make_preference_loss_fn(
        objective="cpo", response_masks=[mask, mask], dpo_beta=0.5, kl_coef=0.0, cpo_sft_weight=1.5
    )([object(), object()], [pi_w, pi_l])
    assert float(loss_c1.item()) > float(loss_c0.item())
