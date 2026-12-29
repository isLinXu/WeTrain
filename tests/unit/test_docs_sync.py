"""Guard against README drifting from the supported-operator registries.

This intentionally does NOT check the advertised test count (that requires a
full collection and is handled by ``scripts/sync_docs.py --check`` in CI). Here
we only assert that the "Supported PyTorch Subset" table matches the runtime
builder registries, so adding/removing an operator in ``spec_runner`` without
updating the docs fails fast under plain ``pytest``.
"""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

import importlib.util
import sys
from pathlib import Path

import pytest

from wetrain.ops.spec_runner import supported_torch_subset

REPO_ROOT = Path(__file__).resolve().parents[2]
README_FILES = [REPO_ROOT / "README.md", REPO_ROOT / "README.zh-CN.md"]


def _load_sync_docs():
    path = REPO_ROOT / "scripts" / "sync_docs.py"
    spec = importlib.util.spec_from_file_location("wetrain_sync_docs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("wetrain_sync_docs", module)
    spec.loader.exec_module(module)
    return module


sync_docs = _load_sync_docs()


def test_supported_subset_source_covers_expected_categories() -> None:
    subset = supported_torch_subset()
    assert set(subset) == {"Modules", "Optimizers", "Schedulers", "Loss functions", "Dataset export"}
    # Sequential is structural but still part of the documented module surface.
    assert "Sequential" in subset["Modules"]
    assert "Linear" in subset["Modules"]


@pytest.mark.parametrize("readme", README_FILES, ids=lambda p: p.name)
def test_readme_subset_table_matches_registries(readme: Path) -> None:
    original = readme.read_text(encoding="utf-8")
    synced = sync_docs.update_subset_table(original, sync_docs.expected_subset_rows())
    assert synced == original, (
        f"{readme.name} 'Supported PyTorch Subset' table is stale. "
        "Run `python scripts/sync_docs.py` to regenerate it."
    )


@pytest.mark.parametrize("broken_source", ["def test_broken(:\n", "import wetrain_missing_collection_dependency\n"])
def test_collection_failure_cannot_publish_partial_count(tmp_path, monkeypatch, broken_source) -> None:
    (tmp_path / "test_ok.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    (tmp_path / "test_broken.py").write_text(broken_source, encoding="utf-8")
    readme = tmp_path / "README.md"
    original = "| Tests | 100 collected |\n"
    readme.write_text(original, encoding="utf-8")
    monkeypatch.setattr(sync_docs, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sync_docs, "README_FILES", [readme])
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    with pytest.raises(RuntimeError, match="refusing to publish a partial test count"):
        sync_docs.main([])
    assert readme.read_text(encoding="utf-8") == original


def test_successful_collection_counts_single_test(tmp_path, monkeypatch) -> None:
    (tmp_path / "test_ok.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    monkeypatch.setattr(sync_docs, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    assert sync_docs.count_tests() == 1
