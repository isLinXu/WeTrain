"""Offline, public CLI checks for control-plane demonstrations."""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from wetrain.cli.control_demos import _recovery
from wetrain.governance import AnchorLifecycleManager


def invoke(work: Path, name: str, *flags: str) -> subprocess.CompletedProcess[str]:
    src = Path(__file__).resolve().parents[2] / "src"
    process = subprocess.run(
        [sys.executable, "-B", "-S", "-m", "wetrain", "demo", name, *flags],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=20,
        env=dict(os.environ, PYTHONPATH=str(src), TMPDIR=str(work), TEMP=str(work), TMP=str(work)),
    )
    assert not list(work.iterdir())
    return process


def run(work: Path, name: str, *flags: str) -> dict[str, Any]:
    p = invoke(work, name, "--json", *flags)
    assert p.returncode == 0, p.stderr
    data: dict[str, Any] = json.loads(p.stdout)
    assert data["demo"] == name
    assert data["clean"] == ("--clean" in flags)
    return data


def test_replica_consensus(tmp_path: Path) -> None:
    result = run(tmp_path, "distributed")
    assert result["independent"]["gap"] > 0
    assert result["independent"]["updates"] == [6, 5]
    assert result["trace"][2]["independent"] == [True, False]
    assert result["trace"][2]["shared"] == [False, False]
    assert result["shared"] == dict(gap=0, split_steps=0, updates=[5, 5])
    clean = run(tmp_path, "distributed", "--clean")
    assert clean["shared"] == clean["independent"] == dict(gap=0, split_steps=0, updates=[6, 6])


def test_checkpoint_fallback(tmp_path: Path) -> None:
    result = run(tmp_path, "recovery")
    assert result["rejected_steps"] == [16]
    assert result["restored_step"] == 8 and result["resume_updates"] == 16
    assert result["verified_exact"] and not result["unchecked_exact"]
    assert result["verified_weight"] == result["reference_weight"]
    clean = run(tmp_path, "recovery", "--clean")
    assert clean["restored_step"] == 16 and clean["rejected_steps"] == []
    assert clean["verified_exact"] and clean["unchecked_exact"]


def test_no_usable_anchor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(AnchorLifecycleManager, "verify_anchor", lambda self, key: (False, "damaged"))
    with pytest.raises(RuntimeError, match="No verified checkpoint"):
        _recovery(tmp_path, False)


def test_adaptive_rates(tmp_path: Path) -> None:
    result = run(tmp_path, "adaptive-lr")
    assert [r["lr"] for r in result["trace"]["adaptive"]] == [1.1] * 3 + [0.55] * 7
    loss = result["final_loss"]
    assert loss["tuned"] < loss["adaptive"] < 1e-10 < loss["fixed"]
    clean = run(tmp_path, "adaptive-lr", "--clean")
    assert clean["trace"]["fixed"] == clean["trace"]["adaptive"] == clean["trace"]["tuned"]


def test_preserve_last_approved_rate(tmp_path: Path) -> None:
    result = run(tmp_path, "agent")
    assert result["violations"] == {"pass_through": 2, "governed": 0}
    assert [row["governed"] for row in result["trace"]] == [4e-5, 4e-5, 2e-5, 2e-5]
    assert all(row["approved"] != bool(row["reasons"]) for row in result["trace"])
    assert all(row["approved"] for row in run(tmp_path, "agent", "--clean")["trace"])


def test_same_log_different_thresholds(tmp_path: Path) -> None:
    result = run(tmp_path, "replay")
    assert (result["original_first"], result["candidate_first"]) == (5, 3)
    same = run(tmp_path, "replay", "--max-kl", "1")
    assert all(r["candidate"] == r["original"] for r in same["trace"])
    assert [r["kl"] for r in same["trace"]] == [r["kl"] for r in result["trace"]]
    assert run(tmp_path, "replay", "--max-kl", "2")["candidate_first"] is None
    clean = run(tmp_path, "replay", "--clean")
    assert clean["candidate_first"] is clean["original_first"] is None
    for invalid in ("0", "-1", "inf", "nan"):
        assert invoke(tmp_path, "replay", "--max-kl", invalid).returncode != 0


@pytest.mark.parametrize(
    ("name", "marker"),
    [
        ("distributed", "simulated ranks"),
        ("recovery", "Verify and resume"),
        ("adaptive-lr", "First update at reduced LR"),
        ("agent", "Out-of-range rates"),
        ("replay", "First veto"),
    ],
)
def test_console(tmp_path: Path, name: str, marker: str) -> None:
    p = invoke(tmp_path, name)
    assert p.returncode == 0 and marker in p.stdout
