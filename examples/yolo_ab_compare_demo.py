"""A/B verification: YOLO baseline (observe-only) vs WeTrain LR governance.

Proves control-plane effectiveness without claiming SOTA accuracy gains:

- baseline: callbacks attached, no LR-mutating agents
- wetrain: AdaptiveLR + StageMachine under InterventionPolicy

Simulated::

    PYTHONPATH=src python examples/yolo_ab_compare_demo.py

Real coco8 smoke::

    PYTHONPATH=src python examples/yolo_ab_compare_demo.py --real --epochs 2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from wetrain import (
    AdaptiveLRAgent,
    Experiment,
    InterventionPolicy,
    MemoryAgent,
    ReportAgent,
    StageMachineAgent,
)
from wetrain.integrations import (
    attach_yolo_callbacks,
    build_yolo_adapter,
    select_yolo_objective,
)


def _run_arm(
    *,
    name: str,
    root: Path,
    govern: bool,
    lr0: float,
    epochs: int,
    real: bool,
    weights: str,
    data: str,
    device: str,
    imgsz: int,
    batch: int,
) -> dict[str, Any]:
    arm_root = root / name
    arm_root.mkdir(parents=True, exist_ok=True)
    builder = (
        Experiment(name)
        .artifacts(arm_root)
        .optimizer("sgd", learning_rate=lr0)
        .goal(primary_metric="map50", direction="max", target=0.999, max_steps=max(epochs * 3, 8))
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    if govern:
        builder = (
            builder.interventions(
                InterventionPolicy.learning_rate(
                    max_calls=12,
                    cooldown_steps=1,
                    min_lr=1e-6,
                    max_lr=0.1,
                )
            )
            .agent(
                StageMachineAgent(
                    warmup_steps=1,
                    plateau_patience=2,
                    recover_patience=2,
                    aggressive_factor=0.5,
                    cooldown_steps=1,
                    target_lr=lr0,
                    start_lr=min(lr0, 0.005),
                    min_delta=1e-4,
                )
            )
            .agent(AdaptiveLRAgent(patience=1, reduce_factor=0.5, min_delta=0.0))
        )

    callbacks = build_yolo_adapter(builder.bridge())
    results = None
    initial_lr = lr0

    if real:
        from ultralytics import YOLO

        model = YOLO(weights)
        attach_yolo_callbacks(model, callbacks)
        results = model.train(
            data=data,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            lr0=lr0,
            lrf=0.01,
            optimizer="SGD",
            device=device,
            project=str((arm_root / "ultralytics").resolve()),
            name="train",
            exist_ok=True,
            verbose=False,
            workers=0,
            plots=False,
            save=True,
        )
    else:
        optimizer = SimpleNamespace(param_groups=[{"lr": lr0}])
        trainer = SimpleNamespace(
            epoch=0,
            metrics={},
            optimizer=optimizer,
            stop_training=False,
            stop=False,
            loss=None,
        )

        class _FakeYOLO:
            def __init__(self) -> None:
                self._hooks: dict[str, list] = {}

            def add_callback(self, event: str, fn: object) -> None:
                self._hooks.setdefault(event, []).append(fn)

            def fire(self, event: str, trainer_obj: object) -> None:
                for fn in self._hooks.get(event, []):
                    fn(trainer_obj)

        yolo = _FakeYOLO()
        attach_yolo_callbacks(yolo, callbacks)
        yolo.fire("on_train_start", trainer)
        for epoch in range(epochs):
            trainer.epoch = epoch
            yolo.fire("on_train_epoch_start", trainer)
            # Flat / slightly worsening loss encourages governance arm to cut LR.
            loss = 1.0 + 0.05 * epoch
            map50 = 0.40 + 0.01 * epoch
            trainer.metrics = {
                "loss": loss,
                "box_loss": loss * 0.6,
                "metrics/mAP50(B)": map50,
                "metrics/mAP50-95(B)": map50 * 0.75,
            }
            trainer.loss = loss
            yolo.fire("on_train_epoch_end", trainer)
            yolo.fire("on_fit_epoch_end", trainer)
            if trainer.stop_training or trainer.stop:
                break
        yolo.fire("on_train_end", trainer)

    state = callbacks.adapter.bridge.state
    final_lr = initial_lr
    if callbacks.adapter.optimizer is not None:
        final_lr = float(callbacks.adapter.optimizer.param_groups[0]["lr"])
    map50 = select_yolo_objective(state.metrics, results=results, objective="map50")
    loss = select_yolo_objective(state.metrics, results=results, objective="loss")
    timeline = callbacks.adapter.bridge.event_log.timeline()
    lr_events = [line for line in timeline if "learning_rate" in line or "adjust_learning_rate" in line]
    return {
        "name": name,
        "govern": govern,
        "status": state.status,
        "steps": state.step,
        "initial_lr": initial_lr,
        "final_lr": final_lr,
        "lr_changed": abs(final_lr - initial_lr) > 1e-12,
        "map50": map50,
        "loss": loss,
        "lr_event_count": len(lr_events),
        "stage_machine": state.diagnostics.get("stage_machine"),
        "shared_topics": sorted((state.diagnostics.get("agent_shared") or {}).keys()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("artifacts/yolo_ab_compare"))
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--data", default="coco8.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr0", type=float, default=0.01)
    args = parser.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)

    common = dict(
        root=args.root,
        lr0=args.lr0,
        epochs=args.epochs,
        real=args.real,
        weights=args.weights,
        data=args.data,
        device=args.device,
        imgsz=args.imgsz,
        batch=args.batch,
    )
    baseline = _run_arm(name="baseline", govern=False, **common)
    governed = _run_arm(name="wetrain", govern=True, **common)

    checks = {
        "both_finished": baseline["status"] != "failed" and governed["status"] != "failed",
        "baseline_lr_stable": baseline["lr_changed"] is False,
        "wetrain_intervened": bool(governed["lr_changed"] or governed["lr_event_count"] > 0),
        "both_have_steps": baseline["steps"] > 0 and governed["steps"] > 0,
    }
    effective = all(checks.values())
    summary = {
        "mode": "real" if args.real else "simulated",
        "effective": effective,
        "checks": checks,
        "baseline": baseline,
        "wetrain": governed,
        "claim": (
            "WeTrain YOLO control plane is effective for observation + optional LR governance. "
            "This A/B does not claim mAP superiority over Ultralytics defaults."
        ),
    }
    out = args.root / "yolo_ab_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(f"mode={summary['mode']}")
    print(f"effective={effective}")
    print(f"checks={checks}")
    print(f"baseline_lr={baseline['initial_lr']}->{baseline['final_lr']} map50={baseline['map50']}")
    print(f"wetrain_lr={governed['initial_lr']}->{governed['final_lr']} map50={governed['map50']}")
    print(f"summary={out}")
    return 0 if effective else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
