"""Unit tests for DAPO and GSPO custom PyTorch objectives on PyTRIO."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))

from pytrio_rl_advanced.train_dapo_gspo import (  # noqa: E402
    SequenceMeta,
    compute_group_advantages,
    make_gspo_loss_fn,
    run_local_smoke_test,
    soft_overlong_penalty,
)


def test_dapo_and_gspo_local_smoke_tests_pass() -> None:
    dapo = run_local_smoke_test("dapo")
    gspo = run_local_smoke_test("gspo")
    assert dapo["passed"] is True
    assert gspo["passed"] is True
    assert all(g > 0.0 for g in dapo["grad_norms"])
    assert all(g > 0.0 for g in gspo["grad_norms"])


def test_soft_overlong_penalty_piecewise_linear() -> None:
    assert soft_overlong_penalty(100, max_tokens=256, overlong_cache=64) == 0.0
    assert soft_overlong_penalty(192, max_tokens=256, overlong_cache=64) == 0.0
    assert soft_overlong_penalty(224, max_tokens=256, overlong_cache=64) == pytest.approx(-0.5)
    assert soft_overlong_penalty(256, max_tokens=256, overlong_cache=64) == -1.0
    assert soft_overlong_penalty(300, max_tokens=256, overlong_cache=64) == -1.0


def test_gspo_original_batch_normalization_denominator() -> None:
    meta = SequenceMeta(
        prompt_len=2,
        completion_len=3,
        sampling_logprobs=[-1.0, -1.0, -1.0],
        advantage=1.0,
        base_reward=1.0,
        length_penalty=0.0,
        shaped_reward=1.0,
        is_correct=True,
        has_valid_format=True,
    )
    lp = torch.tensor([-2.0, -1.0, -1.0, -1.0], dtype=torch.float32, requires_grad=True)
    # Same single active sequence, but normalization_sequences=4 vs 2 -> loss halves.
    loss_n2, _ = make_gspo_loss_fn([meta], normalization_sequences=2, normalization_tokens=6)([object()], [lp])
    loss_n4, m4 = make_gspo_loss_fn([meta], normalization_sequences=4, normalization_tokens=12)([object()], [lp])
    assert float(loss_n4.item()) == pytest.approx(float(loss_n2.item()) / 2.0, abs=1e-6)
    assert m4["gspo/active_sequence_fraction"] == pytest.approx(0.25)
    assert compute_group_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
