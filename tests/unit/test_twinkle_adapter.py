"""Unit tests for ModelScope Twinkle (Tinker-compatible TaaS) control-plane adapter."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import (
    PreCommitGate,
    PreCommitGatePolicy,
    certify_twinkle_control_plane,
)
from wetrain.integrations import (
    TwinkleAdamParams,
    TwinkleControlAdapter,
    auto_attach,
    build_twinkle_adapter,
    detect_framework,
    extract_twinkle_metrics,
)


@dataclass
class _Future:
    val: Any

    def result(self) -> Any:
        return self.val


@dataclass
class _FakeTinkerAdamParams:
    learning_rate: float
    beta1: float = 0.9
    beta2: float = 0.95


class _FakeTwinkleTrainingClient:
    def __init__(self) -> None:
        self.optim_calls: list[Any] = []
        self.saved: list[str] = []
        self.loaded: list[str] = []

    def forward_backward(self, data: dict[str, float], loss_fn: str = "cross_entropy") -> _Future:
        del loss_fn
        return _Future(type("Out", (), {"metrics": dict(data)})())

    def optim_step(self, params: Any) -> _Future:
        self.optim_calls.append(params)
        return _Future(type("OptOut", (), {"metrics": {"optim_done": 1.0}})())

    def save_state(self, name: str) -> _Future:
        uri = f"twinkle://lora/{name}"
        self.saved.append(uri)
        return _Future(type("SaveOut", (), {"path": uri})())

    def load_state(self, path: str) -> _Future:
        self.loaded.append(path)
        return _Future({"ok": True})


def test_twinkle_adapter_governed_step_pre_commit_rollback_and_tinker_adam_params(tmp_path: Path) -> None:
    extracted = extract_twinkle_metrics({"loss:mean": 0.5, "kl:mean": 0.04, "reward:mean": 0.7})
    assert extracted["loss"] == 0.5 and extracted["kl"] == 0.04 and extracted["reward"] == 0.7

    client = _FakeTwinkleTrainingClient()
    assert detect_framework(client) == "twinkle"

    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.10, kl_metric="kl", anchor_interval_steps=2))
    gate.record_anchor(step=0, path="twinkle://lora/init-0")

    exp = (
        Experiment("twinkle-unit", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("ms://Qwen/Qwen3-8B")
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="reward", direction="max", target=1.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=5e-5, max_lr=2e-4))
        .agent(KLDivergenceGuard(max_kl=0.10, metric="kl", reduce_factor=0.5, min_lr=5e-5, cooldown_steps=0))
    )
    adapter = build_twinkle_adapter(exp.bridge(), learning_rate=2e-4, pre_commit_gate=gate)

    # Default TwinkleAdamParams and custom tinker.types.AdamParams class
    default_params = adapter.current_adam_params()
    assert isinstance(default_params, TwinkleAdamParams) and default_params.learning_rate == 2e-4
    tinker_params = adapter.current_adam_params(adam_params_cls=_FakeTinkerAdamParams)
    assert isinstance(tinker_params, _FakeTinkerAdamParams) and tinker_params.learning_rate == 2e-4

    # Step 1 & 2: healthy -> committed, step 2 saves Ping-Pong anchor
    r1 = adapter.run_governed_step(
        client,
        {"loss:mean": 0.6, "kl:mean": 0.02, "reward:mean": 0.55},
        step=1,
        adam_params_cls=_FakeTinkerAdamParams,
    )
    r2 = adapter.run_governed_step(
        client,
        {"loss:mean": 0.55, "kl:mean": 0.03, "reward:mean": 0.60},
        step=2,
        adam_params_cls=_FakeTinkerAdamParams,
    )
    assert r1["committed"] and r2["committed"]
    assert r2["anchor_saved"] == "twinkle://lora/wetrain-twinkle-anchor-step-2"
    assert len(client.optim_calls) == 2

    # Step 3: KL spike -> optim_step SKIPPED, load_state restores step-2 anchor, LR halves to 1e-4
    r3 = adapter.run_governed_step(
        client,
        {"loss:mean": 15.0, "kl:mean": 11.0, "reward:mean": 0.10},
        step=3,
        adam_params_cls=_FakeTinkerAdamParams,
    )
    assert r3["committed"] is False and r3["rolled_back"] is True
    assert len(client.optim_calls) == 2  # skipped!
    assert client.loaded == ["twinkle://lora/wetrain-twinkle-anchor-step-2"]
    assert abs(r3["learning_rate"] - 1e-4) < 1e-12

    # Step 4: clean step uses newly governed 1e-4 LR
    r4 = adapter.run_governed_step(
        client,
        {"loss:mean": 0.52, "kl:mean": 0.02, "reward:mean": 0.65},
        step=4,
        adam_params_cls=_FakeTinkerAdamParams,
    )
    assert r4["committed"] is True
    assert abs(client.optim_calls[-1].learning_rate - 1e-4) < 1e-12

    # auto_attach duck-typing check
    exp2 = Experiment("twinkle-auto", artifact_dir=tmp_path / "aa", enable_checkpoints=False).model("sim")
    attached = auto_attach(exp2.bridge(), target=client)
    assert isinstance(attached, TwinkleControlAdapter)
    exp2.bridge().finish()
    adapter.finish()


def test_twinkle_certifies_l4() -> None:
    rep = certify_twinkle_control_plane()
    assert rep.passed and rep.achieved_level == "L4"
