"""History aliases must sample the same source as instantaneous state queries."""

from __future__ import annotations

import pytest

pytest.importorskip("torch")

import json
from itertools import combinations

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import (
    AdaptiveLRAgent,
    Experiment,
    Goal,
    Graph,
    InterventionPolicy,
    Runtime,
    StateHistoryConfig,
    TorchExperiment,
    TrainingState,
)

LAYERS = ("metrics", "optimization", "representation", "runtime", "data", "diagnostics")


@pytest.mark.parametrize("primary,secondary", list(combinations(LAYERS, 2)))
def test_duplicate_fields_keep_query_precedence_and_both_qualified_histories(primary, secondary):
    state = TrainingState(history_config=StateHistoryConfig(layers=set(LAYERS)))
    for step, value in enumerate([3.0, 2.0, 1.0], 1):
        # Assignment also exercises rebuilding the layer map after replacement.
        setattr(state, primary, {"signal": value})
        setattr(state, secondary, {"signal": 10.0})
        state.record_history(step)
        assert state.query("signal") == state.query("signal", aggregation="last") == value
    assert state.history["signal"] == state.history[f"{primary}.signal"]
    assert state.history[f"{secondary}.signal"] == [(1, 10.0), (2, 10.0), (3, 10.0)]
    assert state.query("signal", aggregation="trend") == -1.0


@pytest.mark.parametrize("primary_value", [None, True, "unavailable", {"nested": 1}])
def test_non_numeric_primary_does_not_promote_a_secondary_signal(primary_value):
    state = TrainingState(metrics={"signal": primary_value}, optimization={"signal": 10.0})
    state.record_history(1)
    assert "signal" not in state.history
    assert state.query("signal") == primary_value
    assert state.query("signal", aggregation="last") is None
    assert state.query("optimization.signal", aggregation="last") == 10.0


@pytest.mark.parametrize("name", ["signal", "learning_rate"])
def test_excluded_primary_layer_does_not_promote_secondary_or_scalar(name):
    state = TrainingState(
        metrics={name: 1.0}, optimization={name: 10.0}, learning_rate=0.1,
        history_config=StateHistoryConfig(layers={"optimization"}),
    )
    state.record_history(1)
    assert name not in state.history
    assert state.query(name) == 1.0
    assert state.query(name, aggregation="last") is None
    assert state.query(f"optimization.{name}", aggregation="last") == 10.0


def test_diagnostics_history_is_opt_in_and_shadows_scalars_even_when_excluded():
    state = TrainingState(diagnostics={"learning_rate": 0.2}, learning_rate=0.1)
    state.record_history(1)
    assert "learning_rate" not in state.history
    assert "diagnostics.learning_rate" not in state.history
    state.history_config.layers.add("diagnostics")
    state.record_history(2)
    assert state.query("learning_rate", aggregation="last") == state.query("learning_rate") == 0.2
    assert state.history["diagnostics.learning_rate"] == [(2, 0.2)]


def test_alias_samples_query_resolution_at_each_step_when_fields_appear_or_disappear():
    state = TrainingState(optimization={"signal": 10.0})
    state.record_history(1)
    state.metrics["signal"] = 2.0
    state.record_history(2)
    del state.metrics["signal"]
    state.record_history(3)
    assert state.history["signal"] == [(1, 10.0), (2, 2.0), (3, 10.0)]
    assert state.history["metrics.signal"] == [(2, 2.0)]
    assert state.history["optimization.signal"] == [(1, 10.0), (2, 10.0), (3, 10.0)]


@pytest.mark.parametrize("limit", [0, 1, 2, None])
def test_duplicate_history_retention_and_same_step_replacement(limit):
    state = TrainingState(history_config=StateHistoryConfig(max_points=limit))
    for step in range(1, 4):
        state.metrics["signal"] = -1.0
        state.optimization["signal"] = 10.0
        state.record_history(step)
        state.metrics["signal"] = float(step)
        state.record_history(step)
    expected = [(1, 1.0), (2, 2.0), (3, 3.0)]
    expected = expected if limit is None else expected[-limit:] if limit else []
    assert state.history["signal"] == state.history["metrics.signal"] == expected
    assert len(state.history["optimization.signal"]) == len(expected)


def test_scalar_history_uses_latest_value_when_recording_the_same_step():
    state = TrainingState(learning_rate=0.1)
    state.record_history(1)
    state.learning_rate = 0.05
    state.record_history(1)
    assert state.history["learning_rate"] == [(1, 0.05)]


@pytest.mark.parametrize("enabled,include_scalars", [(False, True), (True, False)])
def test_history_controls_still_disable_recording(enabled, include_scalars):
    state = TrainingState(
        metrics={"signal": 1.0}, learning_rate=0.1,
        history_config=StateHistoryConfig(enabled=enabled, include_scalars=include_scalars),
    )
    state.record_history(1)
    assert "learning_rate" not in state.history
    assert ("signal" in state.history) == enabled


def test_existing_ambiguous_history_is_not_silently_rewritten():
    state = TrainingState(
        metrics={"signal": 2.0}, optimization={"signal": 10.0},
        history={"signal": [(1, 10.0)], "metrics.signal": [(1, 3.0)]},
    )
    state.record_history(2)
    assert state.history["signal"] == [(1, 10.0), (2, 2.0)]
    assert state.history["metrics.signal"] == [(1, 3.0), (2, 2.0)]


def test_layered_only_snapshot_fallback_respects_current_source():
    state = TrainingState(history={"metrics.signal": [(1, 1.0)], "optimization.signal": [(1, 10.0)]})
    assert state.query("signal", aggregation="last") == 1.0
    state.optimization["signal"] = 10.0
    assert state.query("signal", aggregation="last") == 10.0
    state.metrics["signal"] = 1.0
    assert state.query("signal", aggregation="last") == 1.0


def test_history_survives_json_checkpoint_restore_and_continues_with_same_precedence():
    state = TrainingState(metrics={"loss": 3.0}, optimization={"loss": 10.0})
    state.record_history(1)
    state.step = 1
    runtime = Runtime(step_fn=lambda ctx: {}, graph=Graph(), goal=Goal(max_steps=3))
    assert runtime.restore_from_payload(json.loads(json.dumps({"state": state.to_dict()})))
    restored = runtime.state
    restored.metrics["loss"] = 2.0
    restored.record_history(2)
    assert restored.history["loss"] == restored.history["metrics.loss"] == [(1, 3.0), (2, 2.0)]
    assert restored.history["optimization.loss"] == [(1, 10.0), (2, 10.0)]


@pytest.mark.parametrize("mode", ["managed", "bridge"])
@pytest.mark.parametrize("losses,secondary,expected_lr", [
    ([3.0, 2.0, 1.0], [10.0, 10.0, 10.0], 0.1),
    ([1.0, 1.0, 1.0], [3.0, 2.0, 1.0], 0.05),
])
def test_agent_lr_follows_primary_metric_in_managed_and_native_bridge(mode, losses, secondary, expected_lr, tmp_path):
    # Bound the positive-control plateau intervention to one write, including
    # Managed's final agent pass over the last observation.
    policy = InterventionPolicy.learning_rate(max_calls=1, min_lr=1e-5, max_lr=1)
    agent = AdaptiveLRAgent(patience=2, reduce_factor=0.5)
    if mode == "managed":
        observations = iter(zip(losses, secondary))

        def step_fn(ctx):
            loss, other = next(observations)
            return {"metrics": {"loss": loss}, "optimization": {"loss": other}}

        result = (
            Experiment("history-managed").artifacts(tmp_path)
            .optimizer("sgd", learning_rate=0.1).runtime(step_fn)
            .goal(primary_metric="loss", direction="min", max_steps=3)
            .interventions(policy).agent(agent).run()
        )
        state = result.state
        assert result.graph.get("optimizer").config["learning_rate"] == expected_lr
    else:
        model = nn.Linear(1, 1)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        loader = DataLoader(TensorDataset(torch.ones(1, 1), torch.ones(1, 1)))
        experiment = (
            TorchExperiment("history-bridge").artifacts(tmp_path)
            .torch(model=model, optimizer=optimizer, dataloader=loader, loss_fn=nn.MSELoss())
            .goal(primary_metric="loss", direction="min", max_steps=3)
            .interventions(policy).agent(agent)
        )
        bridge = experiment.bridge(backend=experiment.torch_adapter)
        for step, (loss, other) in enumerate(zip(losses, secondary), 1):
            bridge.observe_step(step=step, metrics={"loss": loss}, optimization={"loss": other})
        state = bridge.state
        assert optimizer.param_groups[0]["lr"] == expected_lr
    assert state.learning_rate == expected_lr
    assert state.query("loss", aggregation="last") == state.query("loss") == losses[-1]
    assert state.history["loss"] == state.history["metrics.loss"]
