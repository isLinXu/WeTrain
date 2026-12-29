"""YOLO-style WeTrain integration demo.

Default mode simulates an Ultralytics-like trainer (no ultralytics required).
With ``--real`` and ultralytics installed, attaches callbacks to a real YOLO
model and runs a short train on the bundled ``coco8`` dataset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy, MemoryAgent, ReportAgent
from wetrain.integrations import attach_yolo_callbacks, build_yolo_adapter


def _build_experiment(root: Path) -> Experiment:
    return (
        Experiment("yolo-wetrain-demo")
        .artifacts(root)
        .optimizer("sgd", learning_rate=0.01)
        .goal(primary_metric="loss", direction="min", target=1e-6, max_steps=20)
        .interventions(
            InterventionPolicy.learning_rate(max_calls=8, cooldown_steps=1, min_lr=1e-5, max_lr=0.05)
        )
        .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )


def run_simulated(root: Path) -> None:
    """Always-available path: fake Ultralytics trainer + WeTrain callbacks."""
    exp = _build_experiment(root)
    bridge = exp.bridge()
    callbacks = build_yolo_adapter(bridge)
    optimizer = SimpleNamespace(param_groups=[{"lr": 0.01}])
    trainer = SimpleNamespace(
        epoch=0,
        metrics={},
        optimizer=optimizer,
        stop_training=False,
        stop=False,
        loss=None,
    )

    # Mimic Ultralytics callback registration.
    class _FakeYOLO:
        def __init__(self) -> None:
            self._hooks: dict[str, list] = {}

        def add_callback(self, name: str, fn: object) -> None:
            self._hooks.setdefault(name, []).append(fn)

        def fire(self, name: str, trainer_obj: object) -> None:
            for fn in self._hooks.get(name, []):
                fn(trainer_obj)

    yolo = _FakeYOLO()
    attach_yolo_callbacks(yolo, callbacks)
    yolo.fire("on_train_start", trainer)

    for epoch in range(6):
        trainer.epoch = epoch
        yolo.fire("on_train_epoch_start", trainer)
        # Flat loss encourages AdaptiveLR to reduce LR.
        trainer.metrics = {"loss": 1.0, "box_loss": 0.6, "cls_loss": 0.4}
        trainer.loss = 1.0
        yolo.fire("on_train_epoch_end", trainer)
        yolo.fire("on_fit_epoch_end", trainer)
        if trainer.stop_training or trainer.stop:
            break
        if callbacks.last_result is not None and callbacks.last_result.should_stop:
            break

    yolo.fire("on_train_end", trainer)
    print(f"mode=simulated status={callbacks.adapter.bridge.state.status}")
    print(f"steps={callbacks.adapter.bridge.state.step}")
    print(f"final_lr={optimizer.param_groups[0]['lr']:.6f}")
    print(f"optimizer_bound={callbacks.adapter.optimizer is optimizer}")
    print("timeline:")
    for line in callbacks.adapter.bridge.event_log.timeline()[-8:]:
        print(f"  {line}")


def run_real(root: Path) -> None:
    try:
        from ultralytics import YOLO
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "ultralytics is not installed. Run without --real, or: pip install ultralytics"
        ) from exc

    exp = _build_experiment(root)
    callbacks = build_yolo_adapter(exp.bridge())
    # nano model + coco8 is the Ultralytics smoke dataset
    model = YOLO("yolo11n.pt")
    attach_yolo_callbacks(model, callbacks)
    model.train(
        data="coco8.yaml",
        epochs=2,
        imgsz=320,
        batch=4,
        device="cpu",
        project=str(root / "yolo-runs"),
        name="wetrain",
        exist_ok=True,
        verbose=False,
    )
    print(f"mode=real status={callbacks.adapter.bridge.state.status}")
    print(f"steps={callbacks.adapter.bridge.state.step}")
    if callbacks.adapter.optimizer is not None:
        print(f"final_lr={callbacks.adapter.optimizer.param_groups[0]['lr']:.6f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="Use installed ultralytics + coco8")
    parser.add_argument("--root", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)
    if args.real:
        run_real(args.root)
    else:
        run_simulated(args.root)


if __name__ == "__main__":
    main(sys.argv[1:])
