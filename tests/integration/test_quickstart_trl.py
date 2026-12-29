"""Compare monitored and native training on the same offline TRL fixture."""

import math

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("datasets")
pytest.importorskip("accelerate")

from examples.quickstart_trl import build_trainer, run

import wetrain
from wetrain.governance import FlightRecorder

pytestmark = [pytest.mark.integration, pytest.mark.torch]


def test_trl_quickstart(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    result = run()
    assert result["framework"] == "trl"
    assert result["updates"] == 2
    assert math.isfinite(result["last_loss"])


def test_trl_quickstart_preserves_sft_updates(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_DATASETS_OFFLINE", "1")
    baseline = build_trainer(str(tmp_path / "baseline"))
    before = baseline.model.get_input_embeddings().weight.detach().clone()
    baseline.train()
    trainer = build_trainer(str(tmp_path / "observed"))
    original_callbacks = list(trainer.callback_handler.callbacks)
    path = tmp_path / "sft.wtflight.jsonl"
    with wetrain.attach(trainer, log_path=path) as monitor:
        trainer.train()

    assert monitor.framework == "trl"
    assert monitor.steps == trainer.state.global_step == baseline.state.global_step == 2
    logged = [row for row in baseline.state.log_history if "loss" in row]
    losses = [row["loss"] for row in logged]
    assert monitor.last_metrics["loss"] == pytest.approx(losses[-1])
    records = FlightRecorder.load(path)
    assert [record.step for record in records] == [1, 2]
    assert [record.metrics["loss"] for record in records] == pytest.approx(losses)
    assert [record.learning_rate for record in records] == pytest.approx([row["learning_rate"] for row in logged])
    assert not torch.equal(trainer.model.get_input_embeddings().weight, before)
    assert trainer.args.learning_rate > trainer.optimizer.param_groups[0]["lr"] == 0.0
    assert trainer.lr_scheduler.state_dict() == baseline.lr_scheduler.state_dict()
    for name, expected in baseline.model.state_dict().items():
        torch.testing.assert_close(trainer.model.state_dict()[name], expected, rtol=0, atol=0)
    assert trainer.callback_handler.callbacks == original_callbacks
