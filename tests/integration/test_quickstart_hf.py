"""Exercise native Trainer with sparse logging and its own scheduler."""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("accelerate")

from examples.quickstart_hf import build_trainer, run

import wetrain
from wetrain.governance import FlightRecorder

pytestmark = [pytest.mark.integration, pytest.mark.torch]


def test_hf_trainer_quickstart(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    summary = run()
    assert summary["framework"] == "huggingface"
    assert summary["updates"] == 3
    assert math.isfinite(summary["last_loss"])


def test_hf_trainer_sparse_logging_preserves_training(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    baseline = build_trainer(str(tmp_path / "baseline"), logging_steps=2)
    before = baseline.model.classifier.weight.detach().clone()
    baseline.train()

    trainer = build_trainer(str(tmp_path / "observed"), logging_steps=2)
    original_callbacks = list(trainer.callback_handler.callbacks)
    log_path = tmp_path / "observed.wtflight.jsonl"
    monitor = wetrain.attach(trainer, log_path=log_path)
    try:
        trainer.train()
    finally:
        monitor.detach()

    # The last update falls between log events. The final Trainer summary has
    # aggregate train_loss, which must not replace the previous logged loss.
    assert monitor.framework == "huggingface"
    assert monitor.steps == trainer.state.global_step == baseline.state.global_step == 3
    losses = [row for row in baseline.state.log_history if "loss" in row]
    assert [row["step"] for row in losses] == [2]
    assert monitor.observations == 1
    assert monitor.last_logged_step == 2
    assert monitor.last_metrics["loss"] == pytest.approx(losses[0]["loss"])
    (record,) = FlightRecorder.load(log_path)
    assert record.step == 2
    assert record.metrics["loss"] == monitor.last_metrics["loss"]
    assert not torch.equal(trainer.model.classifier.weight, before)
    for key, expected in baseline.model.state_dict().items():
        torch.testing.assert_close(trainer.model.state_dict()[key], expected, atol=0, rtol=0)
    assert trainer.lr_scheduler.state_dict() == baseline.lr_scheduler.state_dict()
    assert trainer.callback_handler.callbacks == original_callbacks
