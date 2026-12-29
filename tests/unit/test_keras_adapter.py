"""Dependency-free contract tests for the Keras foreign callback."""
from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

from wetrain import (
    AgentDecision,
    BaseAgent,
    Experiment,
    ForeignStepContext,
    InterventionPolicy,
    InterventionRule,
    NativeActionBinding,
    WarmupLRAgent,
    WorkUnit,
)
from wetrain.integrations import KerasWeTrainCallback, build_keras_callback, keras_learning_rate_binding
from wetrain.integrations.foreign import ForeignTrainerAdapter


class Scalar:
    shape = ()

    def __init__(self, value):
        self.value = value

    def numpy(self):
        return self.value

    def assign(self, value):
        self.value = value


class FakeOptimizer:
    def __init__(self, learning_rate=0.1):
        self.learning_rate = Scalar(learning_rate)
        self._learning_rate = self.learning_rate
        self.iterations = Scalar(0)


class FakeModel:
    def __init__(self, optimizer=None, *, steps_per_execution=1):
        self.optimizer = optimizer or FakeOptimizer()
        self.steps_per_execution = steps_per_execution
        self.stop_training = False


def _install_fake_keras(monkeypatch):
    keras = ModuleType("keras")
    keras.__path__ = []  # type: ignore[attr-defined]
    callbacks = ModuleType("keras.callbacks")

    class Callback:
        def set_model(self, model):
            self.model = model

        def set_params(self, params):
            self.params = params

    callbacks.Callback = Callback  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "keras", keras)
    monkeypatch.setitem(sys.modules, "keras.callbacks", callbacks)


def test_learning_rate_binding_writes_and_reads_live_scalar():
    optimizer = FakeOptimizer(0.1)
    binding = keras_learning_rate_binding(optimizer)

    binding.write(0.025)

    assert binding.current() == pytest.approx(0.025)
    assert optimizer.learning_rate.value == pytest.approx(0.025)
    assert binding.target == "keras.optimizer.learning_rate"


def test_learning_rate_binding_rejects_read_only_values():
    optimizer = SimpleNamespace(_learning_rate=0.1, learning_rate=0.1)

    with pytest.raises(ValueError, match=r"assign\(\)"):
        keras_learning_rate_binding(optimizer)


@pytest.mark.parametrize(
    "optimizer,match",
    [
        (SimpleNamespace(_learning_rate=lambda step: step, learning_rate=Scalar(0.1)), "schedule-based"),
        (
            SimpleNamespace(
                _learning_rate=SimpleNamespace(shape=(2,)),
                learning_rate=SimpleNamespace(shape=(2,)),
            ),
            "must be scalar",
        ),
        (SimpleNamespace(_learning_rate=Scalar(float("nan")), learning_rate=Scalar(float("nan"))), "finite"),
    ],
)
def test_learning_rate_binding_rejects_schedule_vector_and_non_finite(optimizer, match):
    with pytest.raises(ValueError, match=match):
        keras_learning_rate_binding(optimizer)


def _callback(*, steps_per_execution=1, apply_learning_rate=True, root=None):
    experiment = Experiment("keras-callback-test")
    if root is not None:
        experiment.artifacts(root)
    experiment.optimizer("sgd", learning_rate=0.1)
    experiment.goal(primary_metric="loss", direction="min", target=1.0, max_steps=8)
    experiment.interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=1e-6, max_lr=1.0))
    experiment.agent(WarmupLRAgent(warmup_steps=1, target_lr=0.05))
    adapter = ForeignTrainerAdapter(bridge=experiment.bridge(), apply_learning_rate=apply_learning_rate)
    callback = KerasWeTrainCallback(adapter)
    model = FakeModel(steps_per_execution=steps_per_execution)
    callback.set_model(model)
    return callback, model


def test_callback_reports_native_step_writes_lr_and_honors_stop():
    callback, model = _callback()
    callback.on_train_begin()

    model.optimizer.iterations.assign(1)
    callback.on_train_batch_end(0, {"loss": 0.5, "ignored_vector": [1.0, 2.0]})

    assert callback.adapter.bridge.state.step == 1
    assert callback.adapter.current_learning_rate() == pytest.approx(0.05)
    assert callback.last_result is not None and callback.last_result.should_stop
    assert model.stop_training is True
    callback.on_train_end()


def test_callback_records_explicit_work_units_from_native_batch_event():
    exp = (
        Experiment("keras-work-unit-test")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=4)
    )
    adapter = ForeignTrainerAdapter(exp.bridge())
    contexts: list[ForeignStepContext] = []

    def extract(context: ForeignStepContext) -> WorkUnit:
        contexts.append(context)
        return WorkUnit(count=context.native_event["batch"] + 7, name="samples")

    callback = KerasWeTrainCallback(adapter, work_unit_extractor=extract)
    model = FakeModel()
    callback.set_model(model)
    callback.on_train_begin()
    model.optimizer.iterations.assign(1)
    callback.on_train_batch_end(5, {"loss": 0.25})

    assert adapter.bridge.state.data["work_units"] == 12.0
    assert contexts[0].framework == "keras"
    assert contexts[0].native_event["batch"] == 5


def test_keras_builder_forwards_work_unit_extractor_without_runtime_dependency(monkeypatch):
    _install_fake_keras(monkeypatch)

    exp = (
        Experiment("keras-builder-work-unit-test")
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=4)
    )
    callback = build_keras_callback(
        exp.bridge(),
        work_unit_extractor=lambda context: WorkUnit(
            count=context.native_event["batch"] + 1,
            name="samples",
        ),
    )
    model = FakeModel()
    callback.set_model(model)
    callback.on_train_begin()
    model.optimizer.iterations.assign(1)
    callback.on_train_batch_end(3, {"loss": 0.25})

    assert callback.adapter.bridge.state.data["work_units"] == 4.0


def test_keras_callback_applies_governed_native_action_before_next_update(tmp_path, monkeypatch):
    _install_fake_keras(monkeypatch)
    observed_controls = []

    class TemperatureAgent(BaseAgent):
        name = "keras-loss-temperature-agent"

        def decide(self, graph, state):
            current = state.native_action_control("set_loss_temperature")
            observed_controls.append(current)
            if current is not None and current["value"].get("temperature") == 1.0:
                return AgentDecision(
                    action="set_loss_temperature",
                    reason="lower the native loss temperature",
                    payload={"temperature": 0.5},
                )
            return None

        def apply(self, graph, mutations, decision):
            mutations.apply_native_action(decision.payload)

    native = {"temperature": 1.0}

    def normalize(payload):
        if set(payload) != {"temperature"}:
            raise ValueError("temperature payload must contain exactly one field")
        value = payload["temperature"]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("temperature must be numeric")
        value = float(value)
        if not 0.1 <= value <= 2.0:
            raise ValueError("temperature is outside the supported range")
        return {"temperature": value}

    binding = NativeActionBinding(
        action="set_loss_temperature",
        read=lambda: dict(native),
        write=lambda value: native.update(value),
        normalize=normalize,
        target="keras.loss.temperature",
        binding_id="keras-test.loss-temperature.v1",
        write_point="after_train_batch_end_before_next_update",
    )
    experiment = (
        Experiment("keras-native-action-test")
        .artifacts(tmp_path)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .interventions(InterventionPolicy({"set_loss_temperature": InterventionRule(max_calls=1)}))
        .agent(TemperatureAgent())
    )
    callback = build_keras_callback(
        experiment.bridge(),
        control_bindings={"set_loss_temperature": binding},
    )
    model = FakeModel()
    callback.set_model(model)
    callback.on_train_begin()

    weight = 0.0
    observed_temperatures = []
    for batch, target in enumerate((1.0, 1.0)):
        temperature = native["temperature"]
        gradient = 2.0 * (weight - target) * temperature
        weight -= 0.1 * gradient
        model.optimizer.iterations.assign(batch + 1)
        callback.on_train_batch_end(batch, {"loss": (weight - target) ** 2})
        observed_temperatures.append(temperature)

    native_reference = 0.0
    for temperature in (1.0, 0.5):
        native_reference -= 0.1 * (2.0 * (native_reference - 1.0) * temperature)

    assert weight == pytest.approx(native_reference)
    assert observed_temperatures == [1.0, 0.5]
    assert [item["value"]["temperature"] for item in observed_controls] == [1.0, 0.5]
    assert native["temperature"] == pytest.approx(0.5)
    assert callback.adapter.bridge.intervention_tracker.counts == {"set_loss_temperature": 1}
    assert callback.adapter.applied[-1].target == "keras.loss.temperature"
    assert callback.adapter.capabilities().for_action("set_loss_temperature").verification == "readback"
    assert callback.last_result is not None and callback.last_result.should_stop
    callback.on_train_end()


def test_callback_syncs_functional_backend_state_before_control():
    callback, model = _callback()
    sync_calls = []
    model.jax_state_sync = lambda: sync_calls.append("synced")
    callback.on_train_begin()

    model.optimizer.iterations.assign(1)
    callback.on_train_batch_end(0, {"loss": 0.5})

    assert sync_calls == ["synced"]
    assert callback.adapter.bridge.state.step == 1


def test_callback_skips_batches_without_an_optimizer_update():
    callback, model = _callback()
    callback.on_train_begin()

    # Simulate Keras gradient accumulation: callback fires, but the public
    # optimizer iteration does not advance until accumulated gradients are used.
    callback.on_train_batch_end(0, {"loss": 0.8})
    assert callback.adapter.bridge.state.step == 0
    assert callback.last_result is None

    model.optimizer.iterations.assign(1)
    callback.on_train_batch_end(1, {"loss": 0.5})
    assert callback.adapter.bridge.state.step == 1
    assert callback.last_result is not None
    assert callback.last_result.state.metric("loss") == pytest.approx(0.5)


def test_callback_rejects_skipped_native_updates():
    callback, model = _callback()
    callback.on_train_begin()
    model.optimizer.iterations.assign(2)

    with pytest.raises(RuntimeError, match="exactly one optimizer update"):
        callback.on_train_batch_end(0, {"loss": 0.5})
    assert callback.adapter.bridge.state.step == 0


def test_callback_requires_steps_per_execution_one():
    callback, _model = _callback(steps_per_execution=2)

    with pytest.raises(ValueError, match="steps_per_execution=1"):
        callback.on_train_begin()


def test_scheduled_lr_is_observable_when_native_writes_are_disabled():
    callback, model = _callback(apply_learning_rate=False)

    def schedule(step):
        return 0.1 / (step + 1)

    model.optimizer._learning_rate = schedule
    callback.on_train_begin()
    model.optimizer.iterations.assign(1)
    callback.on_train_batch_end(0, {"loss": 0.5})

    assert callback.adapter.bridge.state.step == 1
    assert callback.adapter.learning_rate_binding is not None
    assert callback.adapter.learning_rate_binding.current() == pytest.approx(0.1)


def test_callback_rejects_known_multi_replica_strategy():
    callback, model = _callback()
    model.distribute_strategy = SimpleNamespace(num_replicas_in_sync=2)

    with pytest.raises(ValueError, match="multi-replica"):
        callback.on_train_begin()


def test_callback_restores_matching_sidecar_and_replays_lr(tmp_path):
    source, source_model = _callback(root=tmp_path)
    source.on_train_begin()
    source_model.optimizer.iterations.assign(1)
    source.on_train_batch_end(0, {"loss": 0.5})
    source.adapter.publish_checkpoint(step=1, required=True)

    resumed, resumed_model = _callback(root=tmp_path)
    resumed_model.optimizer.iterations.assign(1)
    resumed.on_train_begin()

    assert resumed.adapter.bridge.state.step == 1
    assert resumed.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    assert resumed.adapter.current_learning_rate() == pytest.approx(0.05)
    assert resumed_model.optimizer.learning_rate.value == pytest.approx(0.05)
