"""Regression tests ensuring ``evaluate_pre_commit`` never strips NaN / Inf."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from wetrain import Experiment
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import (
    build_accelerate_adapter,
    build_areal_adapter,
    build_axolotl_callback,
    build_deepspeed_adapter,
    build_diffusers_adapter,
    build_lerobot_adapter,
    build_megatron_adapter,
    build_mlx_lm_adapter,
    build_openrlhf_adapter,
    build_pytrio_adapter,
    build_ray_train_adapter,
    build_slime_adapter,
    build_torchtitan_adapter,
    build_torchtune_adapter,
    build_trl_callback,
    build_tunix_adapter,
    build_twinkle_adapter,
    build_verl_adapter,
)

_BASE_RL_BUILDERS = [
    ("accelerate", build_accelerate_adapter),
    ("areal", build_areal_adapter),
    ("deepspeed", build_deepspeed_adapter),
    ("diffusers", build_diffusers_adapter),
    ("lerobot", build_lerobot_adapter),
    ("megatron", build_megatron_adapter),
    ("mlx_lm", build_mlx_lm_adapter),
    ("openrlhf", build_openrlhf_adapter),
    ("ray_train", build_ray_train_adapter),
    ("slime", build_slime_adapter),
    ("torchtitan", build_torchtitan_adapter),
    ("torchtune", build_torchtune_adapter),
    ("tunix", build_tunix_adapter),
    ("twinkle", build_twinkle_adapter),
    ("verl", build_verl_adapter),
]


@pytest.mark.parametrize(("name", "builder"), _BASE_RL_BUILDERS)
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_rl_adapters_reject_non_finite_in_pre_commit(name: str, builder, bad_val: float) -> None:
    exp = Experiment(f"nonfinite-{name}").goal(primary_metric="loss", direction="min", target=0.1, max_steps=5)
    gate = PreCommitGate(PreCommitGatePolicy(reject_non_finite=True))
    adapter = builder(exp.bridge(), pre_commit_gate=gate)
    dec = adapter.evaluate_pre_commit({"loss": bad_val, "grad_norm": 1.0}, step=1)
    assert dec.commit is False
    assert any("non_finite" in t for t in dec.triggers)


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_pytrio_rejects_non_finite_in_pre_commit(bad_val: float) -> None:
    exp = Experiment("nonfinite-pytrio").goal(primary_metric="loss", direction="min", target=0.1, max_steps=5)
    gate = PreCommitGate(PreCommitGatePolicy(reject_non_finite=True))
    adapter = build_pytrio_adapter(exp.bridge(), pre_commit_gate=gate)
    dec = adapter.evaluate_pre_commit({"metrics": {"loss": bad_val, "grad_norm": 1.0}}, step=1)
    assert dec.commit is False
    assert any("non_finite" in t for t in dec.triggers)


@pytest.mark.parametrize(("name", "builder"), [("trl", build_trl_callback), ("axolotl", build_axolotl_callback)])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")])
def test_callback_adapters_reject_non_finite_in_pre_commit(name: str, builder, bad_val: float) -> None:
    exp = Experiment(f"nonfinite-{name}").goal(primary_metric="loss", direction="min", target=0.1, max_steps=5)
    gate = PreCommitGate(PreCommitGatePolicy(reject_non_finite=True))
    cb = builder(exp.bridge(), pre_commit_gate=gate)
    cb.on_log(None, SimpleNamespace(global_step=1), None, logs={"loss": bad_val, "grad_norm": 1.0})
    assert cb.last_pre_commit is not None
    assert cb.last_pre_commit.commit is False
    assert any("non_finite" in t for t in cb.last_pre_commit.triggers)
