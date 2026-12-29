"""YOLO metric helpers + simulated autotrain/A/B control-plane checks."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from wetrain.integrations import (
    normalize_yolo_metrics,
    objective_direction,
    select_yolo_objective,
)

REPO = Path(__file__).resolve().parents[2]


def _load_example(name: str):
    path = REPO / "examples" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_normalize_yolo_metrics_aliases() -> None:
    out = normalize_yolo_metrics({"metrics/mAP50(B)": 0.7, "val/box_loss": 1.2})
    assert out["map50"] == 0.7
    assert out["box_loss"] == 1.2


def test_select_yolo_objective_and_direction() -> None:
    metrics = {"metrics/mAP50(B)": 0.55, "loss": 3.0}
    assert select_yolo_objective(metrics, objective="map50") == 0.55
    assert select_yolo_objective(metrics, objective="loss") == 3.0
    assert objective_direction("map50") == "max"
    assert objective_direction("loss") == "min"


def test_yolo_autotrain_simulated_picks_mid_lr(tmp_path: Path) -> None:
    mod = _load_example("yolo_autotrain_demo.py")
    code = mod.main(
        [
            "--root",
            str(tmp_path / "auto"),
            "--objective",
            "map50",
            "--trials",
            "0.001,0.01,0.05",
            "--epochs",
            "2",
        ]
    )
    assert code == 0
    summary = json.loads((tmp_path / "auto" / "yolo_autotrain_summary.json").read_text(encoding="utf-8"))
    assert summary["best"]["variant"]["lr0"] == 0.01
    assert summary["direction"] == "max"


def test_yolo_autotrain_simulated_multi_dim_grid(tmp_path: Path) -> None:
    mod = _load_example("yolo_autotrain_demo.py")
    grid = mod.parse_parameter_grid("lr0=0.001,0.01;batch=4,8;momentum=0.9,0.937")
    assert grid["lr0"] == [0.001, 0.01]
    assert len(mod.expand_grid(grid, defaults={"epochs": 2})) == 8
    code = mod.main(
        [
            "--root",
            str(tmp_path / "grid"),
            "--objective",
            "map50",
            "--grid",
            "lr0=0.001,0.01;batch=4,8;momentum=0.9,0.937",
            "--epochs",
            "2",
        ]
    )
    assert code == 0
    summary = json.loads((tmp_path / "grid" / "yolo_autotrain_summary.json").read_text(encoding="utf-8"))
    assert summary["trial_count"] == 8
    assert set(summary["search_keys"]) == {"batch", "lr0", "momentum"}
    best = summary["best"]["variant"]
    assert best["lr0"] == 0.01
    assert best["batch"] == 8
    assert best["momentum"] == 0.937
    assert summary["ranking_separated"] is True
    if importlib.util.find_spec("matplotlib") is not None:
        plots = summary.get("plots") or []
        assert any(str(p).endswith("ranked_metrics.png") for p in plots)
        assert (tmp_path / "grid" / "plots" / "ranked_metrics.png").is_file()
        assert (tmp_path / "grid" / "plots" / "param_effects.png").is_file()


def test_yolo_ab_compare_simulated_marks_effective(tmp_path: Path) -> None:
    mod = _load_example("yolo_ab_compare_demo.py")
    code = mod.main(["--root", str(tmp_path / "ab"), "--epochs", "4"])
    assert code == 0
    summary = json.loads((tmp_path / "ab" / "yolo_ab_summary.json").read_text(encoding="utf-8"))
    assert summary["effective"] is True
    assert summary["checks"]["baseline_lr_stable"] is True
    assert summary["checks"]["wetrain_intervened"] is True
