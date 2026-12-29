#!/usr/bin/env python3
"""Real Ultralytics YOLO A/B comparison: Bare vs. WeTrain YOLOWeTrainCallbacks.

Trains real YOLOv8n (or specified weights) on coco128.yaml for ``--epochs`` epochs
using unmodified Ultralytics, measuring mAP50, mAP50-95, wall-clock time, and
governed LR trajectory when ``WeTrain`` is attached via ``attach_yolo_callbacks``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.integrations.yolo import (
    attach_yolo_callbacks,
    build_yolo_adapter,
)


def run_arm(arm: str, *, model_name: str, data: str, epochs: int, imgsz: int, batch: int, device: str, seed: int, out_dir: Path) -> dict:
    from ultralytics import YOLO

    model = YOLO(model_name)
    cb = None
    if arm == "wetrain":
        bridge = (
            Experiment(f"yolo-real-{seed}")
            .model("yolov8n", arch="yolo")
            .optimizer("sgd", learning_rate=0.01)
            .goal(primary_metric="map50", direction="max", target=0.99, max_steps=epochs)
            .interventions(
                InterventionPolicy.learning_rate(
                    max_calls=4,
                    cooldown_steps=1,
                    min_lr=1e-4,
                    max_lr=0.05,
                )
            )
            .agent(AdaptiveLRAgent(patience=2, reduce_factor=0.5, min_delta=1e-3, min_lr=1e-4, metric="map50", direction="max"))
            .bridge()
        )
        cb = build_yolo_adapter(bridge, apply_learning_rate=True)
        attach_yolo_callbacks(model, cb)

    t0 = time.perf_counter()
    results = model.train(
        data=data,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        seed=seed,
        deterministic=True,
        amp=False,
        project=str(out_dir),
        name=f"{arm}_s{seed}",
        exist_ok=True,
        verbose=False,
        plots=False,
    )
    wall = time.perf_counter() - t0
    box = getattr(results, "box", None)
    map50 = float(box.map50) if box is not None else float("nan")
    map50_95 = float(box.map) if box is not None else float("nan")
    interventions = 0
    final_lr = None
    if cb is not None:
        final_lr = cb.adapter.optimizer.param_groups[0]["lr"] if cb.adapter.optimizer else None
        interventions = sum(cb.adapter.bridge.state.governance.intervention_counts.values()) if (hasattr(cb.adapter.bridge.state, "governance") and hasattr(cb.adapter.bridge.state.governance, "intervention_counts")) else 0
    return {
        "arm": arm,
        "seed": seed,
        "epochs": epochs,
        "map50": map50,
        "map50_95": map50_95,
        "wall_s": wall,
        "interventions": interventions,
        "final_lr": final_lr,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--data", default="coco128.yaml")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="artifacts/real_fw_ab/yolo")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for arm in ("bare", "wetrain"):
        r = run_arm(
            arm,
            model_name=args.model,
            data=args.data,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            seed=args.seed,
            out_dir=out,
        )
        print("YOLO_REAL", json.dumps(r), flush=True)
        summary.append(r)
    (out / f"summary_s{args.seed}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
