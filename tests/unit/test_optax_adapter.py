"""Structural Optax binding tests: no JAX or Optax dependency required."""
from __future__ import annotations

import os
import subprocess
import sys
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

import pytest

from wetrain import Experiment, InterventionPolicy, WarmupLRAgent
from wetrain.integrations import optax_learning_rate_binding

State = namedtuple("State", "count hyperparams hyperparams_states inner_state")


def initial_state():
    return State(4, {"learning_rate": 0.1, "momentum": 0.9}, {"momentum": object()}, object())


def test_replaces_live_state_without_mutating_old_snapshots():
    original = initial_state()
    live = {"state": original}
    binding = optax_learning_rate_binding(lambda: live["state"], lambda value: live.update(state=value))
    # The native loop returned a new state since adapter creation.
    native = original._replace(count=5, inner_state=object())
    live["state"] = native
    binding.write(0.05)
    updated = live["state"]
    assert binding.current() == 0.05
    assert original.hyperparams["learning_rate"] == native.hyperparams["learning_rate"] == 0.1
    assert updated.count == 5 and updated.inner_state is native.inner_state
    assert updated.hyperparams_states is native.hyperparams_states
    assert updated.hyperparams["momentum"] == 0.9


@pytest.mark.parametrize("state,match", [
    ((), "outer inject_hyperparams"),
    (State(0, {}, {}, ()), "containing learning_rate"),
    (initial_state()._replace(hyperparams_states=None), "replaceable"),
    (initial_state()._replace(hyperparams_states={"learning_rate": object()}), "Scheduled"),
    (initial_state()._replace(hyperparams={"learning_rate": SimpleNamespace(shape=(2,))}), "scalar"),
    (initial_state()._replace(hyperparams={"learning_rate": True}), "float32"),
    (initial_state()._replace(hyperparams={"learning_rate": SimpleNamespace(dtype=SimpleNamespace(kind="f", itemsize=2))}), "float32"),
    (initial_state()._replace(hyperparams={"learning_rate": SimpleNamespace(is_fully_addressable=False)}), "Non-addressable"),
    (initial_state()._replace(hyperparams={"learning_rate": SimpleNamespace(devices=lambda: {0, 1})}), "single-device"),
    (initial_state()._replace(hyperparams={"learning_rate": float("nan")}), "finite"),
    (initial_state()._replace(hyperparams={"learning_rate": -0.1}), "non-negative"),
])
def test_rejects_unsupported_state_before_setter(state, match):
    writes = []
    with pytest.raises(ValueError, match=match):
        optax_learning_rate_binding(lambda: state, writes.append)
    assert not writes


def test_revalidates_schedule_when_native_state_changes():
    live = {"state": initial_state()}
    writes = []
    binding = optax_learning_rate_binding(lambda: live["state"], writes.append)
    live["state"] = live["state"]._replace(hyperparams_states={"learning_rate": object()})
    with pytest.raises(ValueError, match="Scheduled"):
        binding.write(0.05)
    assert not writes


def test_incorrect_setter_latches_readback_failure_and_blocks_checkpoint(tmp_path, monkeypatch):
    state = initial_state()
    binding = optax_learning_rate_binding(lambda: state, lambda value: None)
    adapter = (Experiment("optax-noop").artifacts(tmp_path).optimizer("optax", learning_rate=0.1)
               .goal(max_steps=3).interventions(InterventionPolicy.learning_rate(max_calls=1))
               .agent(WarmupLRAgent(warmup_steps=1, target_lr=0.05))
               .foreign_adapter(learning_rate_binding=binding))
    adapter.distributed_sync = False
    checkpoints = []
    monkeypatch.setattr(adapter.bridge, "save_checkpoint", lambda: checkpoints.append(True))
    with pytest.raises(RuntimeError, match="readback"):
        adapter.report_step({"loss": 1.0}, step=1)
    assert not checkpoints and not adapter.applied
    assert adapter.bridge.state.diagnostics["mutation_recovery_required"]
    with pytest.raises(RuntimeError, match="recovery is required"):
        adapter.report_step({"loss": 0.9}, step=2)
    assert adapter.finish().state.status == "failed"


def test_public_imports_do_not_load_optional_frameworks():
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-S", "-c", "from wetrain.integrations import OptaxLoopAdapter, JaxDistributedCollective, optax_learning_rate_binding; "
         "from wetrain import KerasWeTrainCallback, build_keras_callback, keras_learning_rate_binding; "
         "import sys; assert not {'jax', 'optax', 'torch', 'keras'} & sys.modules.keys()"],
        cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")}, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
