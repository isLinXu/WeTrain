"""Tests for the top-level wetrain.stability shim module."""

from __future__ import annotations

from pathlib import Path


class TestStabilityShim:
    """Cover the thin re-export shim at ``wetrain/stability.py``."""

    def test_shim_imports_all_from_subpackage(self) -> None:
        """The shim must expose the same ``__all__`` as the sub-package."""
        from wetrain import stability as shim_module
        from wetrain.stability import __all__ as subpackage_all

        assert hasattr(shim_module, "__all__")
        assert shim_module.__all__ == subpackage_all

    def test_shim_imports_soak_test_config(self) -> None:
        """``SoakTestConfig`` must be importable through the shim."""
        from wetrain.stability import SoakTestConfig

        assert SoakTestConfig is not None

    def test_shim_imports_run_synthetic_bridge_soak(self) -> None:
        """``run_synthetic_bridge_soak`` must be importable through the shim."""
        from wetrain.stability import run_synthetic_bridge_soak

        assert callable(run_synthetic_bridge_soak)

    def test_shim_imports_run_bridge_validation_suite(self) -> None:
        """``run_bridge_validation_suite`` must be importable through the shim."""
        from wetrain.stability import run_bridge_validation_suite

        assert callable(run_bridge_validation_suite)

    def test_shim_module_has_docstring(self) -> None:
        """The shim module itself must carry a deprecation docstring."""
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "wetrain.stability_shim",
            Path(__file__).resolve().parents[2] / "src" / "wetrain" / "stability.py",
        )
        shim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(shim)  # type: ignore[union-attr]

        assert shim.__doc__ is not None
        assert "shim" in shim.__doc__.lower()

    def test_shim_exports_match_subpackage(self) -> None:
        """Every symbol in ``__all__`` must be reachable on the shim module."""
        from wetrain import stability as shim_module
        from wetrain.stability import __all__ as subpackage_all

        for name in subpackage_all:
            assert hasattr(shim_module, name), f"shim missing export: {name}"
