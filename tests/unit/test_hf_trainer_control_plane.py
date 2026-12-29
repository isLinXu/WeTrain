"""HF Trainer control-plane A/B verification (offline transformers)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load_example(name: str):
    path = REPO / "examples" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None
    or importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
def test_hf_trainer_ab_marks_effective(tmp_path: Path) -> None:
    mod = _load_example("hf_trainer_wetrain_demo.py")
    code = mod.main(["--root", str(tmp_path / "hf"), "--ab", "--max-steps", "8"])
    assert code == 0
    summary = json.loads((tmp_path / "hf" / "hf_trainer_summary.json").read_text(encoding="utf-8"))
    assert summary["effective"] is True
    assert summary["checks"]["baseline_lr_stable"] is True
    assert summary["checks"]["wetrain_intervened"] is True
    assert summary["checks"]["framework_tag_huggingface"] is True
    if importlib.util.find_spec("matplotlib") is not None:
        assert (tmp_path / "hf" / "plots" / "lr_compare.png").is_file()


@pytest.mark.parametrize("direct", [True, False], ids=["direct", "builder"])
def test_hf_trainer_native_callback_dispatch(tmp_path: Path, direct: bool) -> None:
    pytest.importorskip("transformers")
    from transformers.trainer_callback import CallbackHandler, DefaultFlowCallback, TrainerControl, TrainerState

    from wetrain import Experiment, HFTrainerWeTrainCallback, build_hf_trainer_callback

    experiment = Experiment("hf-observe").artifacts(tmp_path).goal(max_steps=2)
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.01}])
    handler = CallbackHandler([DefaultFlowCallback], None, None, optimizer, None)
    if direct:
        callback = HFTrainerWeTrainCallback(experiment.foreign_adapter())
    else:
        callback = build_hf_trainer_callback(experiment.bridge())
    handler.add_callback(callback)

    state, control = TrainerState(), TrainerControl()
    handler.on_init_end(None, state, control)
    handler.on_train_begin(None, state, control)
    handler.on_epoch_begin(None, state, control)
    for step in (1, 2):
        state.global_step = step
        handler.on_log(None, state, control, {"loss": 1 / step})
        assert control.should_training_stop is (step == 2)
    handler.on_train_end(None, state, control)

    assert callback.last_result is not None
    assert callback.last_result.state.step == 2
    assert callback.adapter.optimizer is optimizer
    assert optimizer.param_groups[0]["lr"] == 0.01
    assert not callback.adapter.applied
