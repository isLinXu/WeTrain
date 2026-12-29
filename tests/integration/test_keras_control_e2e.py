"""Real Keras ``fit`` control checks; Keras remains an optional dependency."""
from __future__ import annotations

import os
from importlib.util import find_spec

if "KERAS_BACKEND" not in os.environ:
    for _backend, _module in (("torch", "torch"), ("tensorflow", "tensorflow"), ("jax", "jax")):
        if find_spec(_module) is not None:
            os.environ["KERAS_BACKEND"] = _backend
            break

import numpy as np
import pytest

_KERAS = pytest.importorskip("keras")

from wetrain import Experiment, InterventionPolicy, WarmupLRAgent
from wetrain.integrations import build_keras_callback

pytestmark = [pytest.mark.integration]


def _model(keras, *, learning_rate=0.1):
    inputs = keras.Input(shape=(1,))
    outputs = keras.layers.Dense(
        1,
        kernel_initializer=keras.initializers.Constant([[0.2]]),
        bias_initializer=keras.initializers.Constant([0.1]),
    )(inputs)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=learning_rate),
        loss="mse",
        steps_per_execution=1,
    )
    return model


def _task_family_case(keras, family):
    def constant(value=0.05):
        return keras.initializers.Constant(value)

    if family == "image-classification":
        images = keras.Input(shape=(4, 4, 1), name="image")
        features = keras.layers.Flatten()(images)
        features = keras.layers.Dense(5, activation="relu", kernel_initializer=constant())(features)
        outputs = keras.layers.Dense(3, activation="softmax", kernel_initializer=constant())(features)
        model = keras.Model(images, outputs)
        model.compile(
            optimizer=keras.optimizers.SGD(0.1),
            loss="sparse_categorical_crossentropy",
            steps_per_execution=1,
        )
        x = np.linspace(-0.5, 0.5, num=96, dtype=np.float32).reshape(6, 4, 4, 1)
        y = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int32)
    elif family == "causal-next-token":
        tokens = keras.Input(shape=(4,), dtype="int32", name="tokens")
        initial_embeddings = np.arange(40, dtype=np.float32).reshape(10, 4) / 100.0
        hidden = keras.layers.Embedding(
            10,
            4,
            embeddings_initializer=keras.initializers.Constant(initial_embeddings),
        )(tokens)
        attended = keras.layers.MultiHeadAttention(
            num_heads=2,
            key_dim=2,
            kernel_initializer=constant(),
            dropout=0.0,
        )(hidden, hidden, use_causal_mask=True)
        outputs = keras.layers.Dense(10, kernel_initializer=constant())(attended)
        model = keras.Model(tokens, outputs)
        model.compile(
            optimizer=keras.optimizers.SGD(0.1),
            loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            steps_per_execution=1,
        )
        x = np.asarray(
            [[1, 2, 3, 4], [2, 3, 4, 5], [3, 4, 5, 6], [4, 5, 6, 7], [5, 6, 7, 8], [6, 7, 8, 9]],
            dtype=np.int32,
        )
        y = (x + 1) % 10
    elif family == "multimodal-fusion":
        vision = keras.Input(shape=(4,), name="vision")
        language = keras.Input(shape=(3,), name="language")
        vision_features = keras.layers.Dense(4, activation="relu", kernel_initializer=constant())(vision)
        language_features = keras.layers.Dense(4, activation="relu", kernel_initializer=constant())(language)
        fused = keras.layers.Concatenate()([vision_features, language_features])
        outputs = keras.layers.Dense(3, activation="softmax", kernel_initializer=constant())(fused)
        model = keras.Model({"vision": vision, "language": language}, outputs)
        model.compile(
            optimizer=keras.optimizers.SGD(0.1),
            loss="sparse_categorical_crossentropy",
            steps_per_execution=1,
        )
        x = {
            "vision": np.linspace(-0.5, 0.5, num=24, dtype=np.float32).reshape(6, 4),
            "language": np.linspace(0.4, -0.4, num=18, dtype=np.float32).reshape(6, 3),
        }
        y = np.asarray([0, 1, 2, 0, 1, 2], dtype=np.int32)
    elif family == "box-and-class-heads":
        images = keras.Input(shape=(4, 4, 1), name="image")
        features = keras.layers.Flatten()(images)
        boxes = keras.layers.Dense(4, activation="sigmoid", kernel_initializer=constant(), name="boxes")(features)
        classes = keras.layers.Dense(3, kernel_initializer=constant(), name="classes")(features)
        model = keras.Model(images, {"boxes": boxes, "classes": classes})
        model.compile(
            optimizer=keras.optimizers.SGD(0.1),
            loss={
                "boxes": "mse",
                "classes": keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            },
            loss_weights={"boxes": 1.0, "classes": 0.5},
            steps_per_execution=1,
        )
        x = np.linspace(0.0, 1.0, num=96, dtype=np.float32).reshape(6, 4, 4, 1)
        y = {
            "boxes": np.linspace(0.1, 0.9, num=24, dtype=np.float32).reshape(6, 4),
            "classes": np.asarray([0, 1, 2, 2, 1, 0], dtype=np.int32),
        }
    elif family == "policy-value":
        states = keras.Input(shape=(4,), name="state")
        features = keras.layers.Dense(6, activation="tanh", kernel_initializer=constant())(states)
        policy = keras.layers.Dense(3, activation="softmax", kernel_initializer=constant(), name="policy")(features)
        value = keras.layers.Dense(1, kernel_initializer=constant(), name="value")(features)
        model = keras.Model(states, {"policy": policy, "value": value})
        model.compile(
            optimizer=keras.optimizers.SGD(0.1),
            loss={"policy": "sparse_categorical_crossentropy", "value": "mse"},
            loss_weights={"policy": 1.0, "value": 0.5},
            steps_per_execution=1,
        )
        x = np.linspace(-1.0, 1.0, num=24, dtype=np.float32).reshape(6, 4)
        y = {
            "policy": np.asarray([0, 1, 2, 1, 0, 2], dtype=np.int32),
            "value": np.asarray([[0.2], [0.4], [-0.1], [0.7], [0.1], [-0.3]], dtype=np.float32),
        }
    else:
        raise ValueError(f"Unknown Keras task family: {family}")
    return model, x, y


def _experiment(root, name, *, target=None, agent=False, primary_metric="loss", max_steps=6, warmup_steps=1):
    experiment = (
        Experiment(name)
        .artifacts(root / name)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric=primary_metric, direction="min", target=target, max_steps=max_steps)
    )
    if agent:
        experiment.interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=1e-6, max_lr=1.0))
        experiment.agent(WarmupLRAgent(warmup_steps=warmup_steps, target_lr=0.05))
    return experiment


class _TrackLearningRate(_KERAS.callbacks.Callback):
    def __init__(self):
        self.rates = []

    def set_model(self, model):
        super().set_model(model)

    def set_params(self, params):
        del params

    def on_train_batch_begin(self, batch, logs=None):
        del batch, logs
        self.rates.append(float(_KERAS.ops.convert_to_numpy(self.model.optimizer.learning_rate)))


class _ManualLearningRate(_KERAS.callbacks.Callback):
    def set_model(self, model):
        super().set_model(model)

    def set_params(self, params):
        del params

    def on_train_batch_end(self, batch, logs=None):
        del batch, logs
        if int(_KERAS.ops.convert_to_numpy(self.model.optimizer.iterations)) == 1:
            self.model.optimizer.learning_rate.assign(0.05)


class _ManualValidationLearningRate(_KERAS.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        del logs
        if epoch == 0:
            self.model.optimizer.learning_rate.assign(0.05)


class _StopAfterFirstValidation(_KERAS.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        del logs
        if epoch == 0:
            self.model.stop_training = True


class _StopAfterFirstUpdate(_KERAS.callbacks.Callback):
    def set_model(self, model):
        super().set_model(model)

    def set_params(self, params):
        del params

    def on_train_batch_end(self, batch, logs=None):
        del batch, logs
        if int(_KERAS.ops.convert_to_numpy(self.model.optimizer.iterations)) == 1:
            self.model.stop_training = True


class _PublishSidecarAfterNativeCheckpoint(_KERAS.callbacks.Callback):
    def __init__(self, control_callback):
        super().__init__()
        self.control_callback = control_callback

    def on_train_batch_end(self, batch, logs=None):
        del batch, logs
        step = int(_KERAS.ops.convert_to_numpy(self.model.optimizer.iterations))
        if step == 1:
            self.control_callback.adapter.publish_checkpoint(step=step, required=True)
            self.model.stop_training = True


def _data():
    x = np.asarray([[-1.0], [0.0], [1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    return x, 1.5 * x + 0.25


def _fit(model, callbacks, *, x=None, y=None, epochs=2, validation_data=None):
    default_x, default_y = _data()
    model.fit(
        default_x if x is None else x,
        default_y if y is None else y,
        batch_size=2,
        epochs=epochs,
        shuffle=False,
        callbacks=callbacks,
        validation_data=validation_data,
        verbose=0,
    )


def _assert_same_weights(left, right):
    for lhs, rhs in zip(left.get_weights(), right.get_weights(), strict=True):
        np.testing.assert_array_equal(lhs, rhs)


def test_keras_native_and_observe_only_are_equivalent(tmp_path):
    keras = _KERAS
    native = _model(keras)
    observed = _model(keras)
    callback = build_keras_callback(_experiment(tmp_path, "keras-observe").bridge(), apply_learning_rate=False)
    assert callback.adapter.capabilities().name == "keras3"

    _fit(native, [])
    _fit(observed, [callback])

    _assert_same_weights(native, observed)
    assert int(native.optimizer.iterations) == int(observed.optimizer.iterations) == 6
    assert callback.adapter.bridge.state.step == 6


def test_keras_agent_lr_matches_manual_controlled_reference(tmp_path):
    keras = _KERAS
    controlled = _model(keras)
    reference = _model(keras)
    callback = build_keras_callback(_experiment(tmp_path, "keras-agent", agent=True).bridge())
    agent_rates = _TrackLearningRate()
    reference_rates = _TrackLearningRate()

    _fit(controlled, [agent_rates, callback])
    _fit(reference, [reference_rates, _ManualLearningRate()])

    _assert_same_weights(controlled, reference)
    assert agent_rates.rates == pytest.approx(reference_rates.rates)
    assert agent_rates.rates == pytest.approx([0.1, 0.05, 0.05, 0.05, 0.05, 0.05])
    assert callback.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


def test_keras_validation_metric_drives_agent_at_epoch_boundary(tmp_path):
    train_x, train_y = _data()
    controlled = _model(_KERAS)
    reference = _model(_KERAS)
    callback = build_keras_callback(
        _experiment(
            tmp_path,
            "keras-validation-agent",
            agent=True,
            primary_metric="val_loss",
            max_steps=6,
            warmup_steps=3,
        ).bridge()
    )
    agent_rates = _TrackLearningRate()
    reference_rates = _TrackLearningRate()

    _fit(
        controlled,
        [agent_rates, callback],
        x=train_x,
        y=train_y,
        epochs=2,
        validation_data=(train_x, train_y),
    )
    _fit(
        reference,
        [reference_rates, _ManualValidationLearningRate()],
        x=train_x,
        y=train_y,
        epochs=2,
        validation_data=(train_x, train_y),
    )

    _assert_same_weights(controlled, reference)
    assert agent_rates.rates == pytest.approx(reference_rates.rates)
    assert agent_rates.rates == pytest.approx([0.1, 0.1, 0.1, 0.05, 0.05, 0.05])
    assert callback.adapter.bridge.state.step == 6
    assert callback.adapter.bridge.state.metric("val_loss") is not None
    assert callback.adapter.bridge.state.diagnostics["observation_kind"] == "evaluation"
    assert callback.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


def test_keras_validation_goal_stops_after_the_matching_native_update(tmp_path):
    train_x, train_y = _data()
    controlled = _model(_KERAS)
    reference = _model(_KERAS)
    callback = build_keras_callback(
        _experiment(
            tmp_path,
            "keras-validation-stop",
            target=1e6,
            primary_metric="val_loss",
            max_steps=6,
        ).bridge()
    )

    _fit(
        controlled,
        [callback],
        x=train_x,
        y=train_y,
        epochs=2,
        validation_data=(train_x, train_y),
    )
    _fit(
        reference,
        [_StopAfterFirstValidation()],
        x=train_x,
        y=train_y,
        epochs=2,
        validation_data=(train_x, train_y),
    )

    _assert_same_weights(controlled, reference)
    assert int(_KERAS.ops.convert_to_numpy(controlled.optimizer.iterations)) == 3
    assert callback.adapter.bridge.state.step == 3
    assert callback.last_result is not None and callback.last_result.should_stop
    assert callback.adapter.bridge.state.status == "goal_reached"


@pytest.mark.parametrize(
    "family",
    [
        "image-classification",
        "causal-next-token",
        "multimodal-fusion",
        "box-and-class-heads",
        "policy-value",
    ],
)
def test_keras_task_family_lr_matches_manual_native_reference(tmp_path, family):
    controlled, controlled_x, controlled_y = _task_family_case(_KERAS, family)
    reference, reference_x, reference_y = _task_family_case(_KERAS, family)
    callback = build_keras_callback(_experiment(tmp_path, f"keras-family-agent-{family}", agent=True).bridge())
    agent_rates = _TrackLearningRate()
    reference_rates = _TrackLearningRate()

    _fit(controlled, [agent_rates, callback], x=controlled_x, y=controlled_y)
    _fit(reference, [reference_rates, _ManualLearningRate()], x=reference_x, y=reference_y)

    _assert_same_weights(controlled, reference)
    assert agent_rates.rates == pytest.approx(reference_rates.rates)
    assert agent_rates.rates == pytest.approx([0.1, 0.05, 0.05, 0.05, 0.05, 0.05])
    assert callback.adapter.bridge.state.step == 6
    assert callback.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


@pytest.mark.gpu
def test_keras_torch_cuda_lr_matches_manual_controlled_reference(tmp_path):
    torch = pytest.importorskip("torch")
    if _KERAS.backend.backend() != "torch":
        pytest.skip("Keras CUDA control check requires the PyTorch backend")
    if not torch.cuda.is_available():
        pytest.skip("Keras CUDA control check requires a visible CUDA device")

    controlled = _model(_KERAS).to("cuda")
    reference = _model(_KERAS).to("cuda")
    callback = build_keras_callback(_experiment(tmp_path, "keras-torch-cuda", agent=True).bridge())
    agent_rates = _TrackLearningRate()
    reference_rates = _TrackLearningRate()

    _fit(controlled, [agent_rates, callback])
    _fit(reference, [reference_rates, _ManualLearningRate()])

    assert next(controlled.parameters()).device.type == "cuda"
    _assert_same_weights(controlled, reference)
    assert agent_rates.rates == pytest.approx(reference_rates.rates)
    assert agent_rates.rates == pytest.approx([0.1, 0.05, 0.05, 0.05, 0.05, 0.05])
    assert callback.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}


def test_keras_stop_matches_native_first_update_stop(tmp_path):
    keras = _KERAS
    controlled = _model(keras)
    reference = _model(keras)
    callback = build_keras_callback(_experiment(tmp_path, "keras-stop", target=1e6).bridge())

    _fit(controlled, [callback])
    _fit(reference, [_StopAfterFirstUpdate()])

    _assert_same_weights(controlled, reference)
    assert int(_KERAS.ops.convert_to_numpy(controlled.optimizer.iterations)) == int(
        _KERAS.ops.convert_to_numpy(reference.optimizer.iterations)
    ) == 1
    assert callback.last_result is not None and callback.last_result.should_stop


def test_keras_native_checkpoint_resumes_matching_wetrain_sidecar(tmp_path):
    keras = _KERAS
    native_path = tmp_path / "native-step-one.keras"
    source = _model(keras)
    source_control = build_keras_callback(_experiment(tmp_path, "keras-resume", agent=True).bridge())
    native_checkpoint = keras.callbacks.ModelCheckpoint(str(native_path), save_freq=1)
    publish_after_control = _PublishSidecarAfterNativeCheckpoint(source_control)

    _fit(source, [native_checkpoint, source_control, publish_after_control])

    assert native_path.is_file()
    assert int(keras.ops.convert_to_numpy(source.optimizer.iterations)) == 1
    assert source_control.adapter.bridge.state.step == 1
    assert source_control.adapter.current_learning_rate() == pytest.approx(0.05)

    native_resume = keras.models.load_model(native_path)
    assert int(keras.ops.convert_to_numpy(native_resume.optimizer.iterations)) == 1
    # ModelCheckpoint ran before the WeTrain callback, so this native snapshot
    # has the pre-intervention LR. The matching control sidecar must replay it.
    assert float(keras.ops.convert_to_numpy(native_resume.optimizer.learning_rate)) == pytest.approx(0.1)

    resumed = keras.models.load_model(native_path)
    resumed_control = build_keras_callback(_experiment(tmp_path, "keras-resume", agent=True).bridge())
    next_x, next_y = _data()
    _fit(resumed, [resumed_control], x=next_x[2:4], y=next_y[2:4], epochs=1)

    manual = keras.models.load_model(native_path)
    manual.optimizer.learning_rate.assign(0.05)
    _fit(manual, [], x=next_x[2:4], y=next_y[2:4], epochs=1)

    _assert_same_weights(resumed, manual)
    assert int(keras.ops.convert_to_numpy(resumed.optimizer.iterations)) == 2
    assert int(keras.ops.convert_to_numpy(manual.optimizer.iterations)) == 2
    assert resumed_control.adapter.bridge.state.step == 2
    assert resumed_control.adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    assert float(keras.ops.convert_to_numpy(resumed.optimizer.learning_rate)) == pytest.approx(0.05)
