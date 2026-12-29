"""Verify the callback binding and real updates with site packages disabled."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


def test_scalar_training_and_binding_work_without_optional_packages(tmp_path):
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-S", str(root / "examples/framework_neutral_training.py"), "--output-dir", str(tmp_path)],
        cwd=root, env={**os.environ, "PYTHONPATH": str(root / "src")},
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["conformance"] == {
        "update": "passed",
        "stop": "passed",
        "recovery": "passed",
    }
    assert report["native"]["weight"] == pytest.approx(0.8**3)
    assert report["agent"]["weight"] == pytest.approx(0.8 * 0.9 * 0.9)
    assert report["native"]["used_learning_rates"] == [0.1, 0.1, 0.1]
    assert report["agent"]["used_learning_rates"] == [0.1, 0.05, 0.05]
    assert report["native"]["interventions"] == {}
    assert report["agent"]["interventions"] == {"adjust_learning_rate": 1}
    assert report["agent"]["write_targets"] == ["scalar_sgd.learning_rate"]
