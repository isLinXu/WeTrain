"""Check the Lightning quickstart on CPU, including gradient accumulation."""

from importlib.util import find_spec

import pytest

pytest.importorskip("torch")
if not find_spec("pytorch_lightning") and not find_spec("lightning"):
    pytest.skip("Requires a Lightning Trainer", allow_module_level=True)

from examples import quickstart_lightning

import wetrain
from wetrain.governance import FlightRecorder

pytestmark = [pytest.mark.integration, pytest.mark.torch]


def test_lightning_quickstart_matches_native_training():
    trainer, model, loader = quickstart_lightning.build_training()
    trainer.fit(model, train_dataloaders=loader)
    result = quickstart_lightning.run()
    assert result["framework"] == "lightning"
    assert result["batches"] == len(loader) == 6
    assert result["steps"] == result["trainer_steps"] == trainer.global_step == 3
    assert result["weight"] == model.weight.item() == 1.75
    assert result["loss"] == trainer.callback_metrics["loss"].item()


def test_lightning_accumulation_logs_one_record_per_update(tmp_path):
    trainer, model, loader = quickstart_lightning.build_training()
    log = tmp_path / "steps.wtflight.jsonl"
    with wetrain.attach(trainer, log_path=log) as monitor:
        trainer.fit(model, train_dataloaders=loader)
    records = FlightRecorder.load(log)
    assert monitor.observations == 3
    assert [record.step for record in records] == [1, 2, 3]
    assert [record.metrics["loss"] for record in records] == [4.0, 1.0, 0.25]
    assert [record.learning_rate for record in records] == [0.25] * 3


@pytest.mark.parametrize("namespace", ["pytorch_lightning", "lightning.pytorch"])
def test_lightning_attach_uses_trainer_namespace_and_detaches(namespace):
    pl = pytest.importorskip(namespace)
    trainer = pl.Trainer(accelerator="cpu", devices=1, logger=False, enable_checkpointing=False)
    original = list(trainer.callbacks)
    monitor = wetrain.attach(trainer)
    (added,) = [cb for cb in trainer.callbacks if cb not in original]
    assert isinstance(added, pl.Callback)
    monitor.detach()
    assert trainer.callbacks == original
