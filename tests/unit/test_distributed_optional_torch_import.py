from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_distributed_metrics_import_without_torch() -> None:
    source_root = Path(__file__).resolve().parents[2] / "src"
    script = """
import sys
from importlib.abc import MetaPathFinder

class BlockTorchImports(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch" or fullname.startswith("torch."):
            raise ModuleNotFoundError("PyTorch intentionally blocked by this test", name="torch")
        return None

sys.meta_path.insert(0, BlockTorchImports())
from wetrain import DistributedAggregationConfig, RankResult
from wetrain.torch.distributed import _aggregate_metrics

result = RankResult(rank=0, status="done", state={"metrics": {"loss": 0.5}}, graph={}, timeline=[])
assert _aggregate_metrics([result])["loss"]["mean"] == 0.5
assert DistributedAggregationConfig().histogram_bins == 0
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=source_root.parent,
        env={**os.environ, "PYTHONPATH": str(source_root)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
