"""WeTrain + Ultralytics YOLO: outer-loop autotrain (HPO) + inner LR governance.

Architecture (control plane, not a Trainer fork):
- Ultralytics owns the train loop / ckpt / EMA
- WeTrain observes via YOLO callbacks and may safely sync LR
- ``run_foreign_autotrain`` sweeps trial-level hyperparameters (lr0, batch, ...)

Simulated::

    PYTHONPATH=src python examples/yolo_autotrain_demo.py
    PYTHONPATH=src python examples/yolo_autotrain_demo.py \\
        --grid 'lr0=0.001,0.01;batch=4,8'

Real (prefer mAP objective)::

    PYTHONPATH=src python examples/yolo_autotrain_demo.py --real --objective map50 \\
        --grid 'lr0=0.01,0.05;batch=4,8;momentum=0.9,0.937'
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Mapping
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy, MemoryAgent, ReportAgent
from wetrain.integrations import (
    ForeignTrialConfig,
    attach_yolo_callbacks,
    build_yolo_adapter,
    objective_direction,
    run_foreign_autotrain,
    select_yolo_objective,
)

# Trial params forwarded into Ultralytics ``model.train`` (plus epochs/imgsz/batch/lr0).
_YOLO_TRAIN_KEYS = (
    "lr0",
    "lrf",
    "momentum",
    "weight_decay",
    "warmup_epochs",
    "warmup_momentum",
    "warmup_bias_lr",
    "box",
    "cls",
    "dfl",
    "hsv_h",
    "hsv_s",
    "hsv_v",
    "degrees",
    "translate",
    "scale",
    "shear",
    "fliplr",
    "mosaic",
    "mixup",
)


def _parse_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text:
        raise ValueError("empty grid value")
    lowered = text.lower()
    if lowered in {"true", "false"}:
        return lowered == "true"
    try:
        if re.fullmatch(r"[-+]?\d+", text):
            return int(text)
        return float(text)
    except ValueError:
        return text


def parse_parameter_grid(spec: str) -> dict[str, list[Any]]:
    """Parse ``key=v1,v2;other=a,b`` into a parameter grid."""
    grid: dict[str, list[Any]] = {}
    for chunk in spec.split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"grid entry must look like key=v1,v2 (got {chunk!r})")
        key, raw_values = chunk.split("=", 1)
        key = key.strip()
        values = [_parse_scalar(item) for item in raw_values.split(",") if item.strip()]
        if not key or not values:
            raise ValueError(f"invalid grid entry: {chunk!r}")
        grid[key] = values
    if not grid:
        raise ValueError("empty --grid")
    return grid


def expand_grid(grid: Mapping[str, list[Any]], *, defaults: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Cartesian product of a parameter grid, with optional fixed defaults."""
    keys = list(grid)
    combos: list[dict[str, Any]] = []
    for values in product(*(grid[key] for key in keys)):
        params = dict(defaults or {})
        params.update(dict(zip(keys, values, strict=True)))
        combos.append(params)
    return combos


def _trial_name(params: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key in sorted(params):
        if key == "epochs":
            continue
        value = params[key]
        token = f"{value:g}" if isinstance(value, float) else str(value)
        token = token.replace(".", "p").replace("-", "m")
        parts.append(f"{key}_{token}")
    return "_".join(parts)[:120] or "trial"


def build_trials(
    *,
    grid_spec: str | None,
    lr_trials: str | None,
    epochs: int,
) -> list[ForeignTrialConfig]:
    """Build ForeignTrialConfig list from ``--grid`` or legacy ``--trials`` lr0 list."""
    defaults = {"epochs": epochs}
    if grid_spec:
        combos = expand_grid(parse_parameter_grid(grid_spec), defaults=defaults)
    else:
        lr_values = [float(item.strip()) for item in (lr_trials or "").split(",") if item.strip()]
        if not lr_values:
            raise SystemExit("provide --grid or --trials with at least one value")
        combos = [{"lr0": lr0, **defaults} for lr0 in lr_values]
    return [
        ForeignTrialConfig(
            name=_trial_name(params),
            params=params,
            rationale="trial " + ", ".join(f"{k}={v}" for k, v in params.items() if k != "epochs"),
        )
        for params in combos
    ]


def _yolo_train_overrides(params: Mapping[str, Any]) -> dict[str, Any]:
    """Extract Ultralytics train kwargs present in the trial variant."""
    out: dict[str, Any] = {}
    for key in _YOLO_TRAIN_KEYS:
        if key in params:
            out[key] = params[key]
    return out


def _build_experiment(
    name: str,
    root: Path,
    *,
    max_steps: int,
    lr: float,
    primary_metric: str,
    direction: str,
    inner_govern: bool,
) -> Experiment:
    builder = (
        Experiment(name)
        .artifacts(root)
        .optimizer("sgd", learning_rate=lr)
        .goal(
            primary_metric=primary_metric,
            direction=direction,
            target=1e-6 if direction == "min" else 0.999,
            max_steps=max_steps,
        )
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    if inner_govern:
        builder = (
            builder.interventions(
                InterventionPolicy.learning_rate(
                    max_calls=8,
                    cooldown_steps=1,
                    min_lr=1e-6,
                    max_lr=max(lr * 10.0, 0.1),
                )
            ).agent(AdaptiveLRAgent(patience=2, reduce_factor=0.5, min_delta=0.0))
        )
    return builder


def _best_from_results_csv(save_dir: Path, objective: str) -> dict[str, float]:
    """Read Ultralytics results.csv and return best scalar values seen."""
    path = save_dir / "results.csv"
    if not path.is_file():
        return {}
    import csv

    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    if not rows:
        return {}
    key_map = {
        "map50": "metrics/mAP50(B)",
        "map50_95": "metrics/mAP50-95(B)",
        "loss": "train/box_loss",
        "box_loss": "train/box_loss",
    }
    col = key_map.get(objective, "metrics/mAP50(B)")
    values: list[float] = []
    secondary: list[float] = []
    for row in rows:
        raw = row.get(col)
        if raw in (None, ""):
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
        sec = row.get("metrics/mAP50-95(B)") or row.get("train/box_loss")
        try:
            secondary.append(float(sec) if sec not in (None, "") else float("nan"))
        except ValueError:
            secondary.append(float("nan"))
    if not values:
        return {}
    direction = objective_direction(objective)
    best_idx = max(range(len(values)), key=lambda i: values[i]) if direction == "max" else min(
        range(len(values)), key=lambda i: values[i]
    )
    out = {
        "csv_best": values[best_idx],
        "csv_last": values[-1],
        "csv_epochs": float(len(values)),
    }
    if best_idx < len(secondary) and secondary[best_idx] == secondary[best_idx]:
        out["csv_secondary"] = secondary[best_idx]
    if secondary and secondary[-1] == secondary[-1]:
        out["csv_last_secondary"] = secondary[-1]
    return out


def _rank_score(primary: float, *, direction: str, secondary: float | None = None) -> float:
    """Encode a tiny secondary tie-break into the scalar used by AutoResearch."""
    if secondary is None or secondary != secondary:  # NaN check
        return primary
    eps = 1e-6
    if direction == "max":
        return primary + eps * secondary
    return primary - eps * secondary


def _score(
    callbacks: Any,
    *,
    results: Any | None,
    objective: str,
    save_dir: Path | None = None,
    score_mode: str = "best",
) -> tuple[float, dict[str, float]]:
    csv_stats = _best_from_results_csv(save_dir, objective) if save_dir is not None else {}
    mode = score_mode if score_mode in {"best", "last"} else "best"
    if mode == "last" and "csv_last" in csv_stats:
        value = csv_stats["csv_last"]
        secondary = csv_stats.get("csv_last_secondary")
    else:
        value = csv_stats.get("csv_best")
        secondary = csv_stats.get("csv_secondary")
    if value is None:
        value = select_yolo_objective(
            callbacks.adapter.bridge.state.metrics,
            results=results,
            objective=objective,
        )
    direction = objective_direction(objective)
    if value is None:
        value = float("-inf") if direction == "max" else float("inf")
    if secondary is None:
        alt = "map50_95" if direction == "max" else "box_loss"
        secondary = select_yolo_objective(
            callbacks.adapter.bridge.state.metrics,
            results=results,
            objective=alt,
        )
    rank = _rank_score(float(value), direction=direction, secondary=float(secondary) if secondary is not None else None)
    meta: dict[str, Any] = {"objective_value": float(value), "rank_score": float(rank), "score_mode": mode, **csv_stats}
    if secondary is not None:
        meta["secondary"] = float(secondary)
    return float(rank), meta


def launch_simulated(
    params: Mapping[str, Any],
    *,
    root: Path,
    objective: str,
    inner_govern: bool,
    score_mode: str = "best",
) -> dict[str, Any]:
    """Fake YOLO trainer with a multi-hyperparameter synthetic objective."""
    lr0 = float(params.get("lr0", 0.01))
    epochs = int(params.get("epochs", 3))
    batch = int(params.get("batch", 4))
    momentum = float(params.get("momentum", 0.937))
    weight_decay = float(params.get("weight_decay", 5e-4))
    direction = objective_direction(objective)
    primary = "map50" if direction == "max" else "loss"
    name = f"yolo-sim-{_trial_name(params)}"
    exp = _build_experiment(
        name,
        root,
        max_steps=epochs + 2,
        lr=lr0,
        primary_metric=primary,
        direction=direction,
        inner_govern=inner_govern,
    )
    callbacks = build_yolo_adapter(exp.bridge())
    optimizer = SimpleNamespace(param_groups=[{"lr": lr0, "momentum": momentum, "weight_decay": weight_decay}])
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

    # Prefer mid lr0, batch=8, momentum≈0.937, modest weight_decay.
    distance = abs(lr0 - 0.01)
    batch_pen = abs(batch - 8) * 0.02
    mom_pen = abs(momentum - 0.937) * 0.4
    wd_pen = abs(weight_decay - 5e-4) * 40.0
    for epoch in range(epochs):
        trainer.epoch = epoch
        yolo.fire("on_train_epoch_start", trainer)
        loss = distance * 40.0 + batch_pen * 10.0 + mom_pen + wd_pen + 0.35 + 0.02 * (epochs - epoch)
        map50 = max(0.05, 0.75 - distance * 8.0 - batch_pen - mom_pen - wd_pen + 0.01 * epoch)
        trainer.metrics = {
            "loss": loss,
            "box_loss": loss * 0.6,
            "cls_loss": loss * 0.4,
            "metrics/mAP50(B)": map50,
            "metrics/mAP50-95(B)": map50 * 0.8,
        }
        trainer.loss = loss
        yolo.fire("on_train_epoch_end", trainer)
        yolo.fire("on_fit_epoch_end", trainer)
        if trainer.stop_training or trainer.stop:
            break
        if callbacks.last_result is not None and callbacks.last_result.should_stop:
            break

    yolo.fire("on_train_end", trainer)
    metric, meta = _score(callbacks, results=None, objective=objective, score_mode=score_mode)
    return {
        "status": callbacks.adapter.bridge.state.status,
        "metrics": dict(callbacks.adapter.bridge.state.metrics),
        "metric": metric,
        "variant": dict(params),
        "final_lr": float(optimizer.param_groups[0]["lr"]),
        "steps": int(callbacks.adapter.bridge.state.step),
        "inner_govern": inner_govern,
        "metadata": {"objective_meta": meta, "final_lr": float(optimizer.param_groups[0]["lr"]), "inner_govern": inner_govern},
    }


def launch_real(
    params: Mapping[str, Any],
    *,
    root: Path,
    weights: str,
    data: str,
    device: str,
    objective: str,
    inner_govern: bool,
    score_mode: str = "best",
) -> dict[str, Any]:
    from ultralytics import YOLO

    lr0 = float(params.get("lr0", 0.01))
    epochs = int(params.get("epochs", 1))
    imgsz = int(params.get("imgsz", 320))
    batch = int(params.get("batch", 4))
    direction = objective_direction(objective)
    primary = "map50" if direction == "max" else "loss"
    name = f"yolo-real-{_trial_name(params)}"
    trial_root = root / "trials" / name
    trial_root.mkdir(parents=True, exist_ok=True)
    ultra_dir = (trial_root / "ultralytics" / "train").resolve()

    exp = _build_experiment(
        name,
        trial_root,
        max_steps=max(epochs * 2, 4),
        lr=lr0,
        primary_metric=primary,
        direction=direction,
        inner_govern=inner_govern,
    )
    callbacks = build_yolo_adapter(exp.bridge())
    model = YOLO(weights)
    attach_yolo_callbacks(model, callbacks)
    train_kwargs = {
        "data": data,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "lr0": lr0,
        "lrf": float(params.get("lrf", 0.01)),
        "optimizer": "SGD",
        "device": device,
        "project": str((trial_root / "ultralytics").resolve()),
        "name": "train",
        "exist_ok": True,
        "verbose": False,
        "workers": 0,
        "plots": False,
        "save": True,
        "seed": 0,
    }
    train_kwargs.update(_yolo_train_overrides(params))
    results = model.train(**train_kwargs)

    metric, meta = _score(
        callbacks, results=results, objective=objective, save_dir=ultra_dir, score_mode=score_mode
    )
    final_lr = lr0
    if callbacks.adapter.optimizer is not None:
        final_lr = float(callbacks.adapter.optimizer.param_groups[0]["lr"])

    return {
        "status": callbacks.adapter.bridge.state.status,
        "metrics": dict(callbacks.adapter.bridge.state.metrics),
        "metric": metric,
        "variant": dict(params),
        "final_lr": final_lr,
        "steps": int(callbacks.adapter.bridge.state.step),
        "ultralytics_dir": str(ultra_dir),
        "inner_govern": inner_govern,
        "metadata": {
            "objective_meta": meta,
            "final_lr": final_lr,
            "inner_govern": inner_govern,
            "ultralytics_dir": str(ultra_dir),
        },
    }


def _variant_label(variant: Mapping[str, Any], keys: list[str]) -> str:
    parts = []
    for key in keys:
        if key not in variant:
            continue
        value = variant[key]
        if isinstance(value, float):
            parts.append(f"{key}={value:g}")
        else:
            parts.append(f"{key}={value}")
    return ", ".join(parts) or "trial"


def _load_trial_curve(run: Mapping[str, Any], objective: str) -> tuple[list[int], list[float]]:
    meta = run.get("metadata") if isinstance(run.get("metadata"), Mapping) else {}
    ultra = meta.get("ultralytics_dir") if isinstance(meta, Mapping) else None
    if not ultra:
        return [], []
    path = Path(str(ultra)) / "results.csv"
    if not path.is_file():
        return [], []
    import csv

    key_map = {
        "map50": "metrics/mAP50(B)",
        "map50_95": "metrics/mAP50-95(B)",
        "loss": "train/box_loss",
        "box_loss": "train/box_loss",
    }
    col = key_map.get(objective, "metrics/mAP50(B)")
    epochs: list[int] = []
    values: list[float] = []
    for idx, row in enumerate(csv.DictReader(path.open(encoding="utf-8")), start=1):
        raw = row.get(col)
        if raw in (None, ""):
            continue
        try:
            values.append(float(raw))
        except ValueError:
            continue
        epoch_raw = row.get("epoch")
        try:
            epochs.append(int(float(epoch_raw)) if epoch_raw not in (None, "") else idx)
        except ValueError:
            epochs.append(idx)
    return epochs, values


def write_autotrain_plots(summary: Mapping[str, Any], root: Path) -> list[Path]:
    """Write ranking / curve / param-effect figures under ``root/plots``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    ranked = list(summary.get("ranked_runs") or [])
    objective = str(summary.get("objective", "metric"))
    direction = str(summary.get("direction", "max"))
    search_keys = [str(k) for k in (summary.get("search_keys") or [])]
    best_id = (summary.get("best") or {}).get("proposal_id") if isinstance(summary.get("best"), Mapping) else None

    # 1) Ranked bar chart
    labels = [_variant_label(run.get("variant") or {}, search_keys) for run in ranked]
    metrics = [float(run["metric"]) if run.get("metric") is not None else float("nan") for run in ranked]
    colors = ["#2a9d8f" if run.get("proposal_id") == best_id else "#457b9d" for run in ranked]
    fig, ax = plt.subplots(figsize=(max(8, len(ranked) * 0.9), 5))
    ypos = range(len(ranked))
    ax.barh(list(ypos), metrics, color=colors)
    ax.set_yticks(list(ypos), labels)
    ax.invert_yaxis()
    ax.set_xlabel(f"{objective} ({'higher better' if direction == 'max' else 'lower better'})")
    ax.set_title("Outer-loop HPO ranking")
    fig.tight_layout()
    path = plots_dir / "ranked_metrics.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    written.append(path)

    # 2) Per-trial objective curves (real Ultralytics CSV)
    fig, ax = plt.subplots(figsize=(8, 5))
    drew = 0
    for run in ranked:
        epochs, values = _load_trial_curve(run, objective)
        if not values:
            continue
        label = _variant_label(run.get("variant") or {}, search_keys)
        lw = 2.4 if run.get("proposal_id") == best_id else 1.2
        ax.plot(epochs, values, marker="o", linewidth=lw, label=label)
        drew += 1
    if drew:
        ax.set_xlabel("epoch")
        ax.set_ylabel(objective)
        ax.set_title("Trial objective curves")
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        path = plots_dir / "epoch_curves.png"
        fig.savefig(path, dpi=140)
        written.append(path)
    plt.close(fig)

    # 3) One-factor effect plots for each searched key
    if ranked and search_keys:
        n = len(search_keys)
        fig, axes = plt.subplots(1, n, figsize=(max(4, 3.5 * n), 4), squeeze=False)
        for ax, key in zip(axes[0], search_keys, strict=True):
            buckets: dict[Any, list[float]] = {}
            for run in ranked:
                variant = run.get("variant") or {}
                if key not in variant or run.get("metric") is None:
                    continue
                buckets.setdefault(variant[key], []).append(float(run["metric"]))
            xs = list(buckets)
            ys = [sum(v) / len(v) for v in buckets.values()]
            ax.plot(range(len(xs)), ys, marker="o", color="#e76f51")
            ax.set_xticks(range(len(xs)), [f"{x:g}" if isinstance(x, float) else str(x) for x in xs])
            ax.set_xlabel(key)
            ax.set_ylabel(f"mean {objective}")
            ax.set_title(f"Effect of {key}")
            ax.grid(True, alpha=0.3)
        fig.suptitle("Marginal mean objective by parameter", y=1.02)
        fig.tight_layout()
        path = plots_dir / "param_effects.png"
        fig.savefig(path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="Use installed ultralytics + dataset")
    parser.add_argument("--root", type=Path, default=Path("artifacts/yolo_autotrain"))
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--data", default="coco8.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument(
        "--objective",
        default="map50",
        choices=["map50", "map50_95", "fitness", "loss", "box_loss"],
        help="Trial ranking objective (map* maximize, loss* minimize)",
    )
    parser.add_argument(
        "--trials",
        default=None,
        help="Legacy: comma-separated lr0 values (ignored when --grid is set)",
    )
    parser.add_argument(
        "--grid",
        default=None,
        help="Multi-dim grid, e.g. 'lr0=0.01,0.05;batch=4,8;momentum=0.9,0.937'",
    )
    parser.add_argument(
        "--inner-govern",
        action="store_true",
        help="Enable AdaptiveLR during trials (default: observe-only so search vars stay controlled)",
    )
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True, help="Write PNG plots under root/plots")
    parser.add_argument("--imgsz", type=int, default=None, help="Override imgsz for all trials (also settable via --grid)")
    parser.add_argument(
        "--score-mode",
        choices=["best", "last"],
        default="best",
        help="Rank by results.csv best (default) or last-epoch objective",
    )
    args = parser.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)

    trials = build_trials(
        grid_spec=args.grid,
        lr_trials=args.trials or ("0.001,0.01,0.05" if args.grid is None else None),
        epochs=args.epochs,
    )
    if args.imgsz is not None:
        for trial in trials:
            trial.params.setdefault("imgsz", args.imgsz)
    direction = objective_direction(args.objective)
    # Keys that actually vary across trials (exclude constants like fixed imgsz).
    value_sets: dict[str, set[str]] = {}
    for trial in trials:
        for key, value in trial.params.items():
            if key == "epochs":
                continue
            value_sets.setdefault(key, set()).add(repr(value))
    searched_keys = sorted(key for key, values in value_sets.items() if len(values) > 1)
    if not searched_keys:
        searched_keys = sorted(value_sets)

    if args.real:
        def launch(params: Mapping[str, Any]) -> dict[str, Any]:
            return launch_real(
                params,
                root=args.root,
                weights=args.weights,
                data=args.data,
                device=args.device,
                objective=args.objective,
                inner_govern=args.inner_govern,
                score_mode=args.score_mode,
            )

        mode = "real"
    else:
        def launch(params: Mapping[str, Any]) -> dict[str, Any]:
            return launch_simulated(
                params,
                root=args.root,
                objective=args.objective,
                inner_govern=args.inner_govern,
                score_mode=args.score_mode,
            )

        mode = "simulated"

    report = run_foreign_autotrain(
        question=f"Which YOLO variant wins for objective={args.objective} over {searched_keys}?",
        trials=trials,
        launch=launch,
        primary_metric="metric",
        direction=direction,
        max_rounds=1,
        name="yolo-foreign-autotrain",
    )

    payload = report.to_dict()
    best = None
    if report.best_run is not None:
        best = {
            "proposal_id": report.best_run.proposal_id,
            "metric": report.best_run.metric,
            "variant": report.best_run.variant,
            "metadata": report.best_run.metadata,
        }

    ranked = sorted(
        [
            {
                "proposal_id": run.proposal_id,
                "metric": run.metric,
                "variant": run.variant,
                "status": run.status,
                "metadata": run.metadata,
            }
            for run in report.runs
        ],
        key=lambda item: (item["metric"] is None, item["metric"] if direction == "min" else -(item["metric"] or 0.0)),
    )
    distinct = len({round(float(r["metric"]), 6) for r in ranked if r["metric"] is not None})
    summary = {
        "mode": mode,
        "objective": args.objective,
        "direction": direction,
        "inner_govern": args.inner_govern,
        "score_mode": args.score_mode,
        "search_keys": searched_keys,
        "grid": args.grid,
        "data": args.data if args.real else "simulated",
        "device": args.device if args.real else "cpu",
        "trial_count": len(trials),
        "distinct_metric_count": distinct,
        "ranking_separated": distinct >= 2,
        "best": best,
        "ranked_runs": ranked,
        "report": payload,
        "claim": (
            "Outer-loop autotrain can sweep any trial-level YOLO params via --grid "
            "(lr0/batch/momentum/...). Use observe-only inner loop (default) so search "
            "variables remain the controlled HPO factors."
        ),
    }
    out = args.root / "yolo_autotrain_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")

    plot_paths: list[str] = []
    if args.plot:
        try:
            plot_paths = [str(p) for p in write_autotrain_plots(summary, args.root)]
            summary["plots"] = plot_paths
            out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
        except Exception as exc:  # pragma: no cover - plotting is best-effort
            print(f"plot_error={exc}")

    print(f"mode={mode}")
    print(f"objective={args.objective} direction={direction} inner_govern={args.inner_govern} score_mode={args.score_mode}")
    print(f"search_keys={searched_keys}")
    print(f"trials={len(trials)} distinct_metrics={distinct} ranking_separated={distinct >= 2}")
    print(f"best={best}")
    print(f"summary={out}")
    if plot_paths:
        print(f"plots={plot_paths}")
    for run in ranked:
        print(f"  run id={run['proposal_id']} metric={run['metric']} variant={run['variant']}")
    return 0 if best is not None else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
