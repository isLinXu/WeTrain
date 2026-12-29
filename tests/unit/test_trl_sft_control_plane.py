"""TRL SFTTrainer control-plane A/B verification (offline)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _load_example(name: str):
    path = REPO / "examples" / name
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(importlib.util.find_spec("trl") is None, reason="trl not installed")
@pytest.mark.skipif(importlib.util.find_spec("datasets") is None, reason="datasets not installed")
@pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None
    or importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
def test_trl_sft_ab_marks_effective(tmp_path: Path) -> None:
    mod = _load_example("trl_sft_wetrain_demo.py")
    plot = importlib.util.find_spec("matplotlib") is not None
    code = mod.main(["--root", str(tmp_path / "trl"), "--ab", "--max-steps", "8", "--plot" if plot else "--no-plot"])
    assert code == 0
    summary = json.loads((tmp_path / "trl" / "trl_sft_summary.json").read_text(encoding="utf-8"))
    assert summary["effective"] is True
    assert summary["checks"]["baseline_lr_stable"] is True
    assert summary["checks"]["wetrain_intervened"] is True
    assert (tmp_path / "trl" / "plots" / "lr_compare.png").is_file() is plot
