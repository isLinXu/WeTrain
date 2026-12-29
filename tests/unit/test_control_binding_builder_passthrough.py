from __future__ import annotations

import importlib.util
import sys
from collections import namedtuple
from collections.abc import Mapping, Sequence
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from wetrain import (
    DataWeightsBinding,
    Experiment,
    ForeignStepContext,
    InterventionPolicy,
    InterventionRule,
    NativeActionBinding,
    WorkUnit,
)
from wetrain.integrations import (
    OptaxLoopAdapter,
    PyTorchLoopAdapter,
    build_hf_trainer_callback,
    build_keras_callback,
    build_llamafactory_callback,
    build_ms_swift_callback,
    build_unsloth_callback,
    build_yolo_adapter,
    make_ms_swift_callback_class,
    register_ms_swift_callback,
)


def _binding() -> dict[str, DataWeightsBinding]:
    weights = {"general": 1.0}

    def write(updated: dict[str, float]) -> None:
        weights.clear()
        weights.update(updated)

    return {
        "adjust_data_weights": DataWeightsBinding(
            read=lambda: weights,
            write=write,
            target="native.sampler.source_weights",
        )
    }


def _bridge(name: str, tmp_path) -> Any:
    return (
        Experiment(name)
        .artifacts(tmp_path / name)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .bridge()
    )


def _assert_data_weight_capability(adapter: Any) -> None:
    capability = adapter.capabilities().for_action("adjust_data_weights")
    assert capability.supported
    assert capability.target == "native.sampler.source_weights"
    assert capability.verification == "readback"


def test_callback_builders_forward_native_control_bindings(tmp_path, monkeypatch) -> None:
    binding = _binding()

    def optimizer() -> SimpleNamespace:
        return SimpleNamespace(param_groups=[{"lr": 0.1}])

    callback_builders = (
        build_hf_trainer_callback,
        build_llamafactory_callback,
        build_unsloth_callback,
        build_ms_swift_callback,
    )
    for builder in callback_builders:
        callback = builder(
            _bridge(builder.__name__, tmp_path),
            optimizer=optimizer(),
            control_bindings=binding,
            apply_learning_rate=False,
        )
        _assert_data_weight_capability(callback.adapter)
        assert not callback.adapter.capabilities().for_action("adjust_learning_rate").supported
        assert callback.adapter.apply_learning_rate is False

    yolo = build_yolo_adapter(
        _bridge("yolo", tmp_path),
        optimizer=optimizer(),
        control_bindings=binding,
        apply_learning_rate=False,
    )
    _assert_data_weight_capability(yolo.adapter)
    assert not yolo.adapter.capabilities().for_action("adjust_learning_rate").supported

    pytorch = PyTorchLoopAdapter(
        _bridge("pytorch", tmp_path),
        optimizer=optimizer(),
        control_bindings=binding,
        apply_learning_rate=False,
    )
    _assert_data_weight_capability(pytorch)
    assert not pytorch.capabilities().for_action("adjust_learning_rate").supported

    # The helper only needs jax.process_count at construction; this contract test
    # deliberately avoids importing JAX or running an optimizer update.
    state_type = namedtuple("OptaxState", "count hyperparams hyperparams_states inner_state")
    optax_state = state_type(0, {"learning_rate": 0.01}, {}, object())
    jax = ModuleType("jax")
    jax.process_count = lambda: 1  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jax", jax)
    optax = OptaxLoopAdapter(
        _bridge("optax", tmp_path),
        get_optimizer_state=lambda: optax_state,
        set_optimizer_state=lambda _state: None,
        control_bindings=binding,
        apply_learning_rate=False,
    )
    _assert_data_weight_capability(optax)
    assert not optax.capabilities().for_action("adjust_learning_rate").supported

    # Build the Keras callback without importing its optional runtime.
    keras = ModuleType("keras")
    keras.__path__ = []  # type: ignore[attr-defined]
    keras_callbacks = ModuleType("keras.callbacks")

    class _Callback:
        def __init__(self) -> None:
            pass

    keras_callbacks.Callback = _Callback  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "keras", keras)
    monkeypatch.setitem(sys.modules, "keras.callbacks", keras_callbacks)
    keras_callback = build_keras_callback(
        _bridge("keras", tmp_path),
        control_bindings=binding,
        apply_learning_rate=False,
    )
    _assert_data_weight_capability(keras_callback.adapter)
    assert keras_callback.adapter.apply_learning_rate is False


def _native_action_binding() -> NativeActionBinding:
    native = {"temperature": 1.0}

    def normalize(payload: Mapping[str, Any]) -> dict[str, float]:
        return {"temperature": float(payload["temperature"])}

    return NativeActionBinding(
        action="set_loss_temperature",
        read=lambda: dict(native),
        write=lambda value: native.update(value),
        normalize=normalize,
        target="native.loss.temperature",
        binding_id="test.loss-temperature.v1",
        write_point="before_next_native_update",
    )


def _native_action_bridge(name: str, tmp_path) -> Any:
    return (
        Experiment(name)
        .artifacts(tmp_path / name)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=2)
        .interventions(InterventionPolicy({"set_loss_temperature": InterventionRule(max_calls=2)}))
        .bridge()
    )


def _assert_native_action_capability(adapter: Any) -> None:
    capability = adapter.capabilities().for_action("set_loss_temperature")
    assert capability.supported
    assert capability.target == "native.loss.temperature"
    assert capability.verification == "readback"
    assert capability.write_point == "before_next_native_update"


def test_framework_builders_forward_custom_native_action_bindings(tmp_path, monkeypatch) -> None:
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    callback_builders = (
        build_hf_trainer_callback,
        build_llamafactory_callback,
        build_unsloth_callback,
        build_ms_swift_callback,
    )
    for builder in callback_builders:
        callback = builder(
            _native_action_bridge(f"native-action-{builder.__name__}", tmp_path),
            optimizer=optimizer,
            control_bindings={"set_loss_temperature": _native_action_binding()},
        )
        _assert_native_action_capability(callback.adapter)

    yolo = build_yolo_adapter(
        _native_action_bridge("native-action-yolo", tmp_path),
        optimizer=optimizer,
        control_bindings={"set_loss_temperature": _native_action_binding()},
    )
    _assert_native_action_capability(yolo.adapter)

    pytorch = PyTorchLoopAdapter(
        _native_action_bridge("native-action-pytorch", tmp_path),
        optimizer=optimizer,
        control_bindings={"set_loss_temperature": _native_action_binding()},
    )
    _assert_native_action_capability(pytorch)

    state_type = namedtuple("NativeActionOptaxState", "count hyperparams hyperparams_states inner_state")
    optax_state = state_type(0, {"learning_rate": 0.01}, {}, object())
    jax = ModuleType("jax")
    jax.process_count = lambda: 1  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "jax", jax)
    optax = OptaxLoopAdapter(
        _native_action_bridge("native-action-optax", tmp_path),
        get_optimizer_state=lambda: optax_state,
        set_optimizer_state=lambda _state: None,
        control_bindings={"set_loss_temperature": _native_action_binding()},
    )
    _assert_native_action_capability(optax)

    keras = ModuleType("keras")
    keras.__path__ = []  # type: ignore[attr-defined]
    keras_callbacks = ModuleType("keras.callbacks")

    class _Callback:
        def __init__(self) -> None:
            pass

    keras_callbacks.Callback = _Callback  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "keras", keras)
    monkeypatch.setitem(sys.modules, "keras.callbacks", keras_callbacks)
    keras_callback = build_keras_callback(
        _native_action_bridge("native-action-keras", tmp_path),
        control_bindings={"set_loss_temperature": _native_action_binding()},
    )
    _assert_native_action_capability(keras_callback.adapter)

    transformers = ModuleType("transformers")

    class TrainerCallback:
        pass

    transformers.TrainerCallback = TrainerCallback  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    swift = ModuleType("swift")
    swift.__path__ = []  # type: ignore[attr-defined]
    callbacks = ModuleType("swift.callbacks")
    callbacks.__path__ = []  # type: ignore[attr-defined]
    mapping = ModuleType("swift.callbacks.mapping")
    mapping.callbacks_map = {}  # type: ignore[attr-defined]
    callbacks.mapping = mapping  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "swift", swift)
    monkeypatch.setitem(sys.modules, "swift.callbacks", callbacks)
    monkeypatch.setitem(sys.modules, "swift.callbacks.mapping", mapping)

    swift_callback = make_ms_swift_callback_class(
        _native_action_bridge("native-action-swift-class", tmp_path),
        control_bindings={"set_loss_temperature": _native_action_binding()},
    )()
    _assert_native_action_capability(swift_callback.adapter)

    key = register_ms_swift_callback(
        _native_action_bridge("native-action-swift-registry", tmp_path),
        control_bindings={"set_loss_temperature": _native_action_binding()},
    )
    registered_callback = mapping.callbacks_map[key]()  # type: ignore[attr-defined]
    _assert_native_action_capability(registered_callback.adapter)


def test_hf_family_callback_builders_forward_work_unit_extractor(tmp_path) -> None:
    def extractor(_context: ForeignStepContext) -> WorkUnit:
        return WorkUnit(count=16, name="tokens")

    callback_builders = (
        build_hf_trainer_callback,
        build_llamafactory_callback,
        build_unsloth_callback,
        build_ms_swift_callback,
    )
    for builder in callback_builders:
        callback = builder(
            _bridge(f"work-units-{builder.__name__}", tmp_path),
            optimizer=SimpleNamespace(param_groups=[{"lr": 0.1}]),
            work_unit_extractor=extractor,
        )
        control = SimpleNamespace(should_training_stop=False)
        callback.on_train_begin(None, SimpleNamespace(global_step=0), control)
        callback.on_log(
            None,
            SimpleNamespace(global_step=1, epoch=0.5),
            control,
            logs={"loss": 0.5},
        )
        assert callback.adapter.bridge.state.history["data.work_units"] == [(1, 16.0)]
        assert callback.adapter.bridge.state.categorical_history["data.work_unit_name"] == [
            (1, "tokens")
        ]


def test_distributed_metric_reducer_is_forwarded_by_foreign_builders(tmp_path, monkeypatch) -> None:
    def reducer(rank_metrics: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
        return {"loss": sum(float(metrics["loss"]) for metrics in rank_metrics) / len(rank_metrics)}

    reducer_id = "test.loss-mean-v1"
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.1}])
    hf_builders = (
        build_hf_trainer_callback,
        build_llamafactory_callback,
        build_unsloth_callback,
        build_ms_swift_callback,
    )
    for builder in hf_builders:
        callback = builder(
            _bridge(f"metric-reducer-{builder.__name__}", tmp_path),
            optimizer=optimizer,
            distributed_metric_reducer=reducer,
            distributed_metric_reducer_id=reducer_id,
        )
        assert callback.adapter.distributed_metric_reducer is reducer
        assert callback.adapter.distributed_metric_reducer_id == reducer_id

    yolo = build_yolo_adapter(
        _bridge("metric-reducer-yolo", tmp_path),
        optimizer=optimizer,
        distributed_metric_reducer=reducer,
        distributed_metric_reducer_id=reducer_id,
    )
    assert yolo.adapter.distributed_metric_reducer is reducer
    assert yolo.adapter.distributed_metric_reducer_id == reducer_id

    pytorch = PyTorchLoopAdapter(
        _bridge("metric-reducer-pytorch", tmp_path),
        optimizer=optimizer,
        distributed_metric_reducer=reducer,
        distributed_metric_reducer_id=reducer_id,
    )
    assert pytorch.distributed_metric_reducer is reducer
    assert pytorch.distributed_metric_reducer_id == reducer_id

    # The optional registry path also builds the adapter directly, so verify
    # reducer configuration survives both callback-class construction paths.
    transformers = ModuleType("transformers")

    class TrainerCallback:
        pass

    transformers.TrainerCallback = TrainerCallback  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    swift = ModuleType("swift")
    swift.__path__ = []  # type: ignore[attr-defined]
    callbacks = ModuleType("swift.callbacks")
    callbacks.__path__ = []  # type: ignore[attr-defined]
    mapping = ModuleType("swift.callbacks.mapping")
    mapping.callbacks_map = {}  # type: ignore[attr-defined]
    callbacks.mapping = mapping  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "swift", swift)
    monkeypatch.setitem(sys.modules, "swift.callbacks", callbacks)
    monkeypatch.setitem(sys.modules, "swift.callbacks.mapping", mapping)

    callback_class = make_ms_swift_callback_class(
        _bridge("metric-reducer-swift-class", tmp_path),
        distributed_metric_reducer=reducer,
        distributed_metric_reducer_id=reducer_id,
    )
    callback = callback_class()
    assert callback.adapter.distributed_metric_reducer is reducer
    assert callback.adapter.distributed_metric_reducer_id == reducer_id

    key = register_ms_swift_callback(
        _bridge("metric-reducer-swift-registry", tmp_path),
        distributed_metric_reducer=reducer,
        distributed_metric_reducer_id=reducer_id,
    )
    registered_callback = mapping.callbacks_map[key]()  # type: ignore[attr-defined]
    assert registered_callback.adapter.distributed_metric_reducer is reducer
    assert registered_callback.adapter.distributed_metric_reducer_id == reducer_id


def test_ms_swift_class_and_registry_forward_native_control_bindings(tmp_path, monkeypatch) -> None:
    if importlib.util.find_spec("transformers") is None:
        pytest.skip("transformers is required for the MS-Swift callback class")

    binding = _binding()
    bridge = _bridge("swift-class", tmp_path)
    callback_class = make_ms_swift_callback_class(
        bridge,
        control_bindings=binding,
        apply_learning_rate=False,
    )
    callback = callback_class()
    _assert_data_weight_capability(callback.adapter)
    assert callback.adapter.apply_learning_rate is False

    swift = ModuleType("swift")
    swift.__path__ = []  # type: ignore[attr-defined]
    callbacks = ModuleType("swift.callbacks")
    callbacks.__path__ = []  # type: ignore[attr-defined]
    mapping = ModuleType("swift.callbacks.mapping")
    mapping.callbacks_map = {}  # type: ignore[attr-defined]
    callbacks.mapping = mapping  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "swift", swift)
    monkeypatch.setitem(sys.modules, "swift.callbacks", callbacks)
    monkeypatch.setitem(sys.modules, "swift.callbacks.mapping", mapping)

    key = register_ms_swift_callback(
        _bridge("swift-registry", tmp_path),
        control_bindings=binding,
        apply_learning_rate=False,
    )
    registered_class = mapping.callbacks_map[key]  # type: ignore[attr-defined]
    registered_callback = registered_class()
    _assert_data_weight_capability(registered_callback.adapter)
    assert registered_callback.adapter.apply_learning_rate is False


def test_ms_swift_class_and_registry_forward_work_unit_extractor(tmp_path, monkeypatch) -> None:
    transformers = ModuleType("transformers")

    class TrainerCallback:
        pass

    transformers.TrainerCallback = TrainerCallback  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    def extractor(_context: ForeignStepContext) -> WorkUnit:
        return WorkUnit(count=32, name="tokens")

    def assert_work_units(callback: Any) -> None:
        control = SimpleNamespace(should_training_stop=False)
        callback.on_train_begin(None, SimpleNamespace(global_step=0), control)
        callback.on_log(
            None,
            SimpleNamespace(global_step=1, epoch=0.5),
            control,
            logs={"loss": 0.5},
        )
        assert callback.adapter.bridge.state.history["data.work_units"] == [(1, 32.0)]

    class_callback = make_ms_swift_callback_class(
        _bridge("swift-work-unit-class", tmp_path),
        work_unit_extractor=extractor,
    )()
    assert_work_units(class_callback)

    swift = ModuleType("swift")
    swift.__path__ = []  # type: ignore[attr-defined]
    callbacks = ModuleType("swift.callbacks")
    callbacks.__path__ = []  # type: ignore[attr-defined]
    mapping = ModuleType("swift.callbacks.mapping")
    mapping.callbacks_map = {}  # type: ignore[attr-defined]
    callbacks.mapping = mapping  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "swift", swift)
    monkeypatch.setitem(sys.modules, "swift.callbacks", callbacks)
    monkeypatch.setitem(sys.modules, "swift.callbacks.mapping", mapping)

    key = register_ms_swift_callback(
        _bridge("swift-work-unit-registry", tmp_path),
        work_unit_extractor=extractor,
    )
    registered_callback = mapping.callbacks_map[key]()  # type: ignore[attr-defined]
    assert_work_units(registered_callback)
