"""Unit tests for L4 PyTRIO AutoTrain + ExperimentMemory cross-run selection."""

from __future__ import annotations

import sys
from pathlib import Path

from wetrain import ExperimentMemory

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))

from pytrio_autotrain_demo import run_pytrio_autotrain  # noqa: E402


def test_pytrio_autotrain_sweeps_objectives_selects_winner_and_persists_memory(tmp_path: Path) -> None:
    summary = run_pytrio_autotrain(
        root=tmp_path,
        trial_names=["ln_kl_dpo", "simpo", "ipo", "cpo"],
        primary_metric="dpo/margin",
        direction="max",
        steps=3,
        real=False,
    )
    assert summary["mode"] == "simulated"
    assert summary["trials_run"] == 4
    assert summary["memory_records"] == 4
    assert summary["winner"] is not None
    assert summary["winner"]["proposal_id"] == "simpo"

    # Verify ExperimentMemory persisted all 4 trial records on disk for cross-run reuse.
    mem = ExperimentMemory(Path(summary["memory_path"]))
    records = mem.records()
    assert len(records) == 4
    assert {r["tags"]["objective"] for r in records} == {"ln_kl_dpo", "simpo", "ipo", "cpo"}
