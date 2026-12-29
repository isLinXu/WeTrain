"""Exercise the public demo without loading third-party packages."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from wetrain.cli.safety_demo import _AdamW


def demo(*args: str) -> subprocess.CompletedProcess[str]:
    src = Path(__file__).resolve().parents[2] / "src"
    return subprocess.run(
        [sys.executable, "-S", "-m", "wetrain", "demo", "safety", *args],
        text=True,
        capture_output=True,
        env=dict(os.environ, PYTHONPATH=str(src)),
    )


def results(*args: str) -> list[dict[str, Any]]:
    process = demo("--json", *args)
    process.check_returncode()
    runs: list[dict[str, Any]] = json.loads(process.stdout)["runs"]
    return runs


def test_demo_fault() -> None:
    bare, rollback, gate = results()
    assert [r["updates"] for r in (bare, rollback, gate)] == [24, 24, 23]
    assert bare["weights"][:8] == rollback["weights"][:8] == gate["weights"][:8]
    assert gate["weights"][7] == gate["weights"][8] == rollback["weights"][8]
    assert gate["weights"][9] > gate["weights"][8] > rollback["weights"][9]
    assert gate["interventions"] == rollback["interventions"]
    assert [e["step"] for e in gate["interventions"]] == [8]
    assert gate["interventions"][0]["triggers"][0].startswith("grad_norm_exceeded:")
    assert rollback["probe"]["weight_preserved"] and not rollback["probe"]["optimizer_preserved"]
    assert gate["probe"]["optimizer_preserved"]
    assert gate["mse"] < rollback["mse"] < bare["mse"]
    output = demo().stdout
    for row in (bare, rollback, gate):
        assert f"{row['mse']:.6f}" in output


def test_demo_clean_and_threshold_controls() -> None:
    for args in [("--clean",), ("--max-grad-norm", "200")]:
        runs = results(*args)
        assert len({r["mse"] for r in runs}) == 1
        assert all(r["updates"] == 24 and not r["interventions"] for r in runs)
    assert "blocked healthy data" in demo("--clean", "--max-grad-norm", "1").stdout
    for invalid in ("nan", "inf", "0", "-1"):
        assert demo("--max-grad-norm", invalid).returncode != 0


def test_scalar_optimizer_matches_torch() -> None:
    torch = pytest.importorskip("torch")
    w = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.AdamW([w], lr=0.1, weight_decay=0.01)
    state = _AdamW()
    for step in range(1, 25):
        target = -50.0 if step == 8 else 2.0
        optimizer.zero_grad()
        ((w - target) ** 2).backward()
        optimizer.step()
        state = state.step(2 * (state.weight - target))
        assert state.weight == pytest.approx(w.item(), abs=1e-12)
        assert state.first == pytest.approx(optimizer.state[w]["exp_avg"].item(), abs=1e-12)
        assert state.second == pytest.approx(optimizer.state[w]["exp_avg_sq"].item(), abs=1e-12)


def test_readme_chart_and_numbers_match_demo() -> None:
    root = Path(__file__).resolve().parents[2]
    from scripts.render_safety_demo import render

    chart = root / "docs/assets/training-safety.svg"
    assert chart.read_text(encoding="utf-8") == render()
    runs = results()
    for name in ("README.md", "README.zh-CN.md"):
        text = (root / name).read_text(encoding="utf-8")
        zh = name == "README.zh-CN.md"
        asset = "training-safety.zh-CN.svg" if zh else "training-safety.svg"
        assert f"docs/assets/{asset}" in text
        assert chart.with_name(asset).read_text(encoding="utf-8") == render(zh)
        for row in runs:
            assert f"{row['mse']:.6f}" in text
