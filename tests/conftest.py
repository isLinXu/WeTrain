from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_HAS_TORCH = importlib.util.find_spec("torch") is not None
_HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def pytest_ignore_collect(collection_path: Path, config: Any) -> bool:
    if _HAS_TORCH and _HAS_NUMPY:
        return False
    try:
        text = collection_path.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001
        return False
    if not _HAS_TORCH and (
        "import torch" in text
        or "from torch " in text
        or "wetrain.ops.spec_runner" in text
        or "TorchExperiment" in text
    ):
        return True
    if not _HAS_NUMPY and ("import numpy" in text or "from numpy" in text or "ops.tracking" in text):
        return True
    return False

