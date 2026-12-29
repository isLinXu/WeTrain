"""HF Trainer control-plane A/B verification (offline transformers)."""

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


@pytest.mark.skipif(
    importlib.util.find_spec("transformers") is None
    or importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("accelerate") is None,
    reason="transformers, torch or accelerate not installed",
)
def test_hf_trainer_ab_marks_effective(tmp_path: Path) -> None:
    mod = _load_example("hf_trainer_wetrain_demo.py")
    code = mod.main(["--root", str(tmp_path / "hf"), "--ab", "--max-steps", "8"])
    assert code == 0
    summary = json.loads((tmp_path / "hf" / "hf_trainer_summary.json").read_text(encoding="utf-8"))
    assert summary["effective"] is True
    assert summary["checks"]["baseline_lr_stable"] is True
    assert summary["checks"]["wetrain_intervened"] is True
    assert summary["checks"]["framework_tag_huggingface"] is True
    if importlib.util.find_spec("matplotlib") is not None:
        assert (tmp_path / "hf" / "plots" / "lr_compare.png").is_file()
