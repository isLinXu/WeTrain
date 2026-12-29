from __future__ import annotations

import json

import pytest

from wetrain import Goal, Graph, Runtime, TrainingState, TypedLayer
from wetrain.core.state_layers import create_diagnostics_layer, create_metrics_layer


def test_training_state_coerces_initial_dicts_to_typed_layers() -> None:
    state = TrainingState(
        metrics={"loss": 1.0},
        optimization={"learning_rate": 0.1},
        runtime={"optimizer_name": "sgd"},
        diagnostics={"custom": {"accepted": True}},
    )

    assert isinstance(state.metrics, TypedLayer)
    assert isinstance(state.optimization, TypedLayer)
    assert state.query("loss") == 1.0
    assert state.query("optimizer_name") == "sgd"
    assert state.to_dict()["metrics"] == {"loss": 1.0}
    assert dict(state.diagnostics)["custom"] == {"accepted": True}


def test_native_action_control_returns_a_detached_structured_observation() -> None:
    state = TrainingState(
        diagnostics={
            "foreign_native_action_controls": {
                "set_loss_temperature": {
                    "binding_id": "trainer.loss-temperature.v1",
                    "value": {"temperature": 0.5, "sources": ["hard"]},
                }
            }
        }
    )

    observation = state.native_action_control("set_loss_temperature")

    assert observation == {
        "binding_id": "trainer.loss-temperature.v1",
        "value": {"temperature": 0.5, "sources": ["hard"]},
    }
    assert observation is not None
    observation["value"]["sources"].append("mutated")
    assert state.native_action_control("set_loss_temperature") == {
        "binding_id": "trainer.loss-temperature.v1",
        "value": {"temperature": 0.5, "sources": ["hard"]},
    }
    assert state.native_action_control("other_action") is None


def test_native_action_control_rejects_malformed_observation() -> None:
    state = TrainingState(
        diagnostics={
            "foreign_native_action_controls": {
                "set_loss_temperature": {"binding_id": "trainer.loss-temperature.v1", "value": None}
            }
        }
    )

    with pytest.raises(ValueError, match="has no object value"):
        state.native_action_control("set_loss_temperature")

    state.diagnostics["foreign_native_action_controls"] = {
        "set_loss_temperature": {"binding_id": " trainer.loss-temperature.v1 ", "value": {"temperature": 0.5}}
    }
    with pytest.raises(ValueError, match="binding identity"):
        state.native_action_control("set_loss_temperature")

    with pytest.raises(ValueError, match="trimmed"):
        state.native_action_control(" set_loss_temperature")


def test_typed_layer_warns_on_known_field_type_mismatch() -> None:
    layer = create_metrics_layer()

    with pytest.warns(UserWarning, match="Field 'loss' expected"):
        layer["loss"] = "bad"

    assert layer["loss"] == "bad"


def test_typed_layer_strict_mode_rejects_unknown_fields() -> None:
    layer = create_metrics_layer(strict=True)

    with pytest.raises(KeyError, match="Unknown field"):
        layer["new_metric"] = 1.0


def test_diagnostics_layer_accepts_unknown_fields_in_phase_2a() -> None:
    layer = create_diagnostics_layer(strict=False)
    layer["experiment_note"] = "keep this flexible"

    assert layer.to_dict() == {"experiment_note": "keep this flexible"}


def test_diagnostics_layer_knows_agent_states() -> None:
    layer = create_diagnostics_layer(strict=True)
    layer["agent_states"] = {"curriculum-agent": {"state": "observing"}}

    assert layer["agent_states"]["curriculum-agent"]["state"] == "observing"


def test_typed_layers_remain_history_compatible() -> None:
    state = TrainingState()
    state.step = 1
    state.metrics["loss"] = 1.0
    state.runtime["model_dtype"] = "float32"
    state.record_history()

    assert state.history["metrics.loss"] == [(1, 1.0)]
    assert "runtime.model_dtype" not in state.history


def test_training_state_history_queries_support_core_aggregations() -> None:
    state = TrainingState()
    losses = [1.0, 0.8, 0.5]
    learning_rates = [0.1, 0.05, 0.025]
    for step, (loss, learning_rate) in enumerate(zip(losses, learning_rates), start=1):
        state.step = step
        state.metrics["loss"] = loss
        state.learning_rate = learning_rate
        state.record_history()

    assert state.query("loss", aggregation="sliding_mean", window=2) == pytest.approx(0.65)
    assert state.query("metrics.loss", aggregation="mean") == pytest.approx(sum(losses) / len(losses))
    assert state.query("loss", aggregation="trend", window=3) == pytest.approx(-0.25)
    assert state.query("learning_rate", aggregation="delta", window=2) == pytest.approx(-0.025)
    assert state.query("metrics.loss", aggregation="min") == pytest.approx(0.5)
    assert state.query("metrics.loss", aggregation="max") == pytest.approx(1.0)
    assert state.query("metrics.loss", aggregation="last") == pytest.approx(0.5)


def test_training_state_history_query_uses_layered_fallback_for_unqualified_names() -> None:
    state = TrainingState()
    state.step = 1
    state.optimization["gradient_norm"] = 2.0
    state.record_history()
    state.step = 2
    state.optimization["gradient_norm"] = 1.0
    state.record_history()

    assert state.query("gradient_norm", aggregation="delta") == pytest.approx(-1.0)


def test_work_unit_name_is_preserved_as_per_step_categorical_history() -> None:
    state = TrainingState(data={"work_units": 8, "work_unit_name": "tokens", "work_unit_scope": "global"})
    state.record_history(1)
    state.data["work_units"] = 4
    state.data["work_unit_name"] = "samples"
    state.data["work_unit_scope"] = "global"
    state.record_history(2)

    assert state.history["data.work_units"] == [(1, 8.0), (2, 4.0)]
    assert state.categorical_history["data.work_unit_name"] == [(1, "tokens"), (2, "samples")]
    assert state.categorical_history["data.work_unit_scope"] == [(1, "global"), (2, "global")]
    assert state.query("work_unit_name", aggregation="last") is None


def test_work_unit_categorical_history_survives_runtime_restore() -> None:
    state = TrainingState(data={"work_units": 8, "work_unit_name": "tokens"})
    state.record_history(1)
    runtime = Runtime(step_fn=lambda ctx: {}, graph=Graph(), goal=Goal(max_steps=2))

    restored = runtime.restore_from_payload(json.loads(json.dumps({"state": state.to_dict()})))

    assert restored is True
    assert runtime.state.categorical_history["data.work_unit_name"] == [(1, "tokens")]


def test_training_state_history_respects_max_point_retention() -> None:
    state = TrainingState()
    state.history_config.max_points = 2
    for step, loss in enumerate([3.0, 2.0, 1.0], start=1):
        state.step = step
        state.metrics["loss"] = loss
        state.record_history()

    assert state.history["metrics.loss"] == [(2, 2.0), (3, 1.0)]
    assert state.query("loss", aggregation="mean") == pytest.approx(1.5)


def test_training_state_history_query_rejects_unknown_aggregation() -> None:
    state = TrainingState()
    state.step = 1
    state.metrics["loss"] = 1.0
    state.record_history()

    with pytest.raises(ValueError, match="Unsupported state aggregation"):
        state.query("loss", aggregation="median")
