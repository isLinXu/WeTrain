"""Unit & real-Accelerator integration tests for HuggingFace Accelerate and Ray Train."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import (
    PreCommitGate,
    PreCommitGatePolicy,
    certify_accelerate_control_plane,
    certify_ray_train_control_plane,
)
from wetrain.integrations import (
    AccelerateControlAdapter,
    auto_attach,
    build_accelerate_adapter,
    build_ray_train_adapter,
    detect_framework,
    normalize_accelerate_metrics,
    normalize_ray_train_metrics,
)


def test_real_huggingface_accelerate_closed_loop(tmp_path: Path) -> None:
    """Real end-to-end test using installed ``accelerate.Accelerator`` + PyTorch."""
    torch = pytest.importorskip("torch")
    accelerate = pytest.importorskip("accelerate")

    torch.manual_seed(42)
    accelerator = accelerate.Accelerator(cpu=True)
    assert detect_framework(accelerator) == "accelerate"

    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-2)
    model, optimizer = accelerator.prepare(model, optimizer)

    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=5.0, grad_norm_metric="grad_norm"))
    gate.record_anchor(step=0, path="accelerate://anchor-0")

    exp = (
        Experiment("real-accelerate-test", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("tiny-mlp")
        .optimizer("adamw", learning_rate=2e-2)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=5e-3, max_lr=2e-2))
        .agent(KLDivergenceGuard(max_kl=5.0, metric="grad_norm", reduce_factor=0.5, min_lr=5e-3, cooldown_steps=0))
    )
    adapter = build_accelerate_adapter(
        exp.bridge(),
        accelerator=accelerator,
        optimizer=optimizer,
        pre_commit_gate=gate,
    )
    assert adapter.is_main_process is True

    # Step 1: normal forward/backward/step via real Accelerator
    x = torch.randn(16, 4)
    y = torch.randn(16, 1)
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(x), y)
    accelerator.backward(loss)
    grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0).item())
    dec1 = adapter.evaluate_pre_commit({"train_loss": float(loss.item()), "grad_norm": grad_norm}, step=1)
    assert dec1 is not None and dec1.commit is True
    optimizer.step()
    adapter.report_accelerate_step({"train_loss": float(loss.item()), "grad_norm": grad_norm}, step=1)
    assert abs(optimizer.param_groups[0]["lr"] - 2e-2) < 1e-12

    # Step 2: toxic gradient spike -> PreCommitGate blocks optimizer.step(), governed LR halves on real AcceleratedOptimizer
    dec2 = adapter.evaluate_pre_commit({"train_loss": 25.0, "grad_norm": 42.0}, step=2)
    assert dec2 is not None and not dec2.commit and dec2.should_rollback
    assert dec2.safe_anchor_path == "accelerate://anchor-0"
    adapter.report_accelerate_step({"train_loss": 25.0, "grad_norm": 42.0}, step=2)
    assert abs(optimizer.param_groups[0]["lr"] - 1e-2) < 1e-12
    adapter.finish()


def test_ray_train_adapter_report_forwarding_and_lr_governance(tmp_path: Path) -> None:
    class _DummyOpt:
        def __init__(self, lr: float = 2e-4) -> None:
            self.param_groups = [{"lr": lr}]

    assert normalize_accelerate_metrics({"train_loss": 1.2, "max_grad_norm": 2.3})["grad_norm"] == 2.3
    assert normalize_ray_train_metrics({"training_loss": 1.1, "global_grad_norm": 3.4})["grad_norm"] == 3.4

    gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=5.0, grad_norm_metric="grad_norm"))
    gate.record_anchor(step=0, path="ray://anchor-0")
    exp = (
        Experiment("ray-train-test", artifact_dir=tmp_path, enable_checkpoints=False)
        .model("sim-ray-worker")
        .optimizer("adamw", learning_rate=2e-4)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
        .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=5e-5, max_lr=2e-4))
        .agent(KLDivergenceGuard(max_kl=5.0, metric="grad_norm", reduce_factor=0.5, min_lr=5e-5, cooldown_steps=0))
    )
    opt = _DummyOpt(lr=2e-4)
    adapter = build_ray_train_adapter(exp.bridge(), optimizer=opt, pre_commit_gate=gate)

    reported: list[tuple[dict[str, Any], Any]] = []

    def _fake_ray_report(metrics: dict[str, Any], checkpoint: Any = None) -> None:
        reported.append((dict(metrics), checkpoint))

    adapter.report_ray_step(
        {"train_loss": 1.8, "grad_norm": 0.9},
        step=1,
        checkpoint="ckpt_1",
        ray_report_fn=_fake_ray_report,
    )
    assert len(reported) == 1
    assert reported[0][0]["wetrain/lr"] == 2e-4 and reported[0][1] == "ckpt_1"

    dec2 = adapter.evaluate_pre_commit({"train_loss": 12.0, "grad_norm": 30.0}, step=2)
    assert dec2 is not None and not dec2.commit and dec2.safe_anchor_path == "ray://anchor-0"
    adapter.report_ray_step({"train_loss": 12.0, "grad_norm": 30.0}, step=2, ray_report_fn=_fake_ray_report)
    assert abs(opt.param_groups[0]["lr"] - 1e-4) < 1e-12
    assert abs(reported[1][0]["wetrain/lr"] - 1e-4) < 1e-12

    # Also verify auto_attach explicit dispatch for accelerate
    exp2 = Experiment("aa-acc", artifact_dir=tmp_path / "aa", enable_checkpoints=False).model("sim")
    assert isinstance(auto_attach(exp2.bridge(), target=opt, framework="accelerate"), AccelerateControlAdapter)
    exp2.bridge().finish()
    adapter.finish()


def test_accelerate_and_ray_train_certify_l4() -> None:
    rep_acc = certify_accelerate_control_plane()
    rep_ray = certify_ray_train_control_plane()
    assert rep_acc.passed and rep_acc.achieved_level == "L4"
    assert rep_ray.passed and rep_ray.achieved_level == "L4"
