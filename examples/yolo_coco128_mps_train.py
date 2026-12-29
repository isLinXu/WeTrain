"""Full real Ultralytics YOLO training on coco128 with WeTrain (MPS).

Ultralytics owns the train loop / checkpoints; WeTrain observes and may sync LR.

Example::

    PYTHONPATH=src python examples/yolo_coco128_mps_train.py
    PYTHONPATH=src python examples/yolo_coco128_mps_train.py --epochs 100 --batch 16
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from wetrain import (
    AdaptiveLRAgent,
    Experiment,
    InterventionPolicy,
    MemoryAgent,
    ReportAgent,
    StageMachineAgent,
)
from wetrain.integrations import attach_yolo_callbacks, build_yolo_adapter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/yolo_coco128_mps"))
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--data", default="coco128.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    try:
        import torch
        from ultralytics import YOLO
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"ultralytics/torch required: {exc}") from exc

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("MPS is not available on this machine.")

    args.root.mkdir(parents=True, exist_ok=True)
    project = (args.root / "ultralytics").resolve()

    exp = (
        Experiment("yolo-coco128-mps")
        .artifacts(args.root)
        .optimizer("sgd", learning_rate=args.lr0)
        .goal(
            primary_metric="map50",
            direction="max",
            target=0.999,
            max_steps=max(args.epochs * 2, args.epochs + 5),
        )
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=24,
                cooldown_steps=2,
                min_lr=1e-6,
                max_lr=0.1,
            )
        )
        .agent(
            StageMachineAgent(
                warmup_steps=5,
                plateau_patience=8,
                recover_patience=6,
                aggressive_factor=0.5,
                cooldown_steps=2,
                target_lr=args.lr0,
                start_lr=min(args.lr0, 0.005),
                min_delta=1e-4,
            )
        )
        .agent(AdaptiveLRAgent(patience=6, reduce_factor=0.5, min_delta=1e-4))
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    callbacks = build_yolo_adapter(exp.bridge())
    model = YOLO(args.weights)
    attach_yolo_callbacks(model, callbacks)

    print(
        f"starting real YOLO train device={args.device} data={args.data} "
        f"epochs={args.epochs} imgsz={args.imgsz} batch={args.batch} lr0={args.lr0}"
    )
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr0,
        lrf=0.01,
        optimizer="SGD",
        device=args.device,
        project=str(project),
        name="coco128",
        exist_ok=True,
        verbose=True,
        workers=args.workers,
        plots=True,
        save=True,
        patience=50,
    )

    state = callbacks.adapter.bridge.state
    final_lr = None
    if callbacks.adapter.optimizer is not None:
        final_lr = float(callbacks.adapter.optimizer.param_groups[0]["lr"])

    results_dict = getattr(results, "results_dict", None) if results is not None else None
    save_dir = getattr(getattr(model, "trainer", None), "save_dir", None)
    summary = {
        "device": args.device,
        "data": args.data,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "lr0": args.lr0,
        "status": state.status,
        "steps": state.step,
        "metrics": dict(state.metrics),
        "best_metric": state.best_metric,
        "final_lr": final_lr,
        "stage_machine": state.diagnostics.get("stage_machine"),
        "ultralytics_results": results_dict,
        "save_dir": str(save_dir) if save_dir is not None else str(project / "coco128"),
        "shared_topics": sorted((state.diagnostics.get("agent_shared") or {}).keys()),
    }
    out = args.root / "train_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(f"status={summary['status']}")
    print(f"steps={summary['steps']}")
    print(f"final_lr={summary['final_lr']}")
    print(f"best_metric={summary['best_metric']}")
    print(f"save_dir={summary['save_dir']}")
    print(f"summary={out}")
    return 0 if state.status != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
