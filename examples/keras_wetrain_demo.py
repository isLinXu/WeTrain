"""Simulated-by-default Keras callback demo; pass --real for a tiny real Keras fit."""
from __future__ import annotations

import argparse
from pathlib import Path

from wetrain import Experiment, InterventionPolicy, WarmupLRAgent
from wetrain.integrations import KerasWeTrainCallback, build_keras_callback
from wetrain.integrations.foreign import ForeignTrainerAdapter


class _Scalar:
    shape = ()

    def __init__(self, value: int | float) -> None:
        self.value = value

    def numpy(self) -> int | float:
        return self.value

    def assign(self, value: int | float) -> None:
        self.value = value


class _SimulatedOptimizer:
    def __init__(self) -> None:
        self.learning_rate = _Scalar(0.1)
        self._learning_rate = self.learning_rate
        self.iterations = _Scalar(0)


class _SimulatedModel:
    steps_per_execution = 1

    def __init__(self) -> None:
        self.optimizer = _SimulatedOptimizer()
        self.stop_training = False


def _experiment(root: Path, name: str):
    return (
        Experiment(name)
        .artifacts(root)
        .optimizer("sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", max_steps=4)
        .interventions(InterventionPolicy.learning_rate(max_calls=1))
        .agent(WarmupLRAgent(warmup_steps=1, target_lr=0.05))
    )


def _simulated(root: Path) -> None:
    model = _SimulatedModel()
    adapter = ForeignTrainerAdapter(bridge=_experiment(root, "keras-simulated").bridge())
    callback = KerasWeTrainCallback(adapter)
    callback.set_model(model)
    callback.on_train_begin()
    loss = 1.0
    for step in range(1, 8):
        loss *= 1.0 - float(model.optimizer.learning_rate.numpy())
        model.optimizer.iterations.assign(step)
        callback.on_train_batch_end(step - 1, {"loss": loss})
        print(f"simulated_step={step} loss={loss:.4f} next_lr={model.optimizer.learning_rate.numpy():.4f}")
        if model.stop_training:
            break
    callback.on_train_end()
    print(f"simulated_status={adapter.bridge.state.status} observed_steps={adapter.bridge.state.step}")


def _real(root: Path) -> None:
    try:
        import keras
        import numpy as np
    except ImportError as exc:
        raise SystemExit(f"Keras demo needs Keras 3 and a backend; install `pip install -e '.[keras]'`: {exc}") from exc

    inputs = keras.Input(shape=(1,))
    outputs = keras.layers.Dense(1)(inputs)
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=keras.optimizers.SGD(learning_rate=0.1), loss="mse", steps_per_execution=1)
    experiment = _experiment(root, "keras-real")
    callback = build_keras_callback(experiment.bridge())
    x = np.asarray([[-1.0], [0.0], [1.0], [2.0]], dtype=np.float32)
    model.fit(x, 2 * x + 0.25, batch_size=2, epochs=3, shuffle=False, callbacks=[callback], verbose=0)
    print(f"keras_backend={keras.backend.backend()} observed_steps={callback.adapter.bridge.state.step}")
    print(f"final_learning_rate={float(model.optimizer.learning_rate):.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/keras"))
    parser.add_argument("--real", action="store_true", help="run a real Keras 3 Model.fit() smoke test")
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.real:
        _real(args.root)
    else:
        _simulated(args.root)


if __name__ == "__main__":
    main()
