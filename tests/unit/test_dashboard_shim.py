"""Tests for the top-level wetrain.dashboard shim module."""

from __future__ import annotations

from pathlib import Path


class TestDashboardShim:
    """Cover the thin re-export shim at ``wetrain/dashboard.py``."""

    def test_shim_imports_all_from_subpackage(self) -> None:
        """The shim must expose the same ``__all__`` as the sub-package."""
        from wetrain import dashboard as shim_module
        from wetrain.dashboard import __all__ as subpackage_all

        assert hasattr(shim_module, "__all__")
        assert shim_module.__all__ == subpackage_all

    def test_shim_imports_dashboard_exporter(self) -> None:
        """``DashboardExporter`` must be importable through the shim."""
        from wetrain.dashboard import DashboardExporter

        assert DashboardExporter is not None

    def test_shim_imports_dashboard_snapshot(self) -> None:
        """``DashboardSnapshot`` must be importable through the shim."""
        from wetrain.dashboard import DashboardSnapshot

        assert DashboardSnapshot is not None

    def test_shim_imports_serve_dashboard(self) -> None:
        """``serve_dashboard`` must be importable through the shim."""
        from wetrain.dashboard import serve_dashboard

        assert callable(serve_dashboard)

    def test_shim_module_has_docstring(self) -> None:
        """The shim module itself must carry a deprecation docstring."""
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "wetrain.dashboard_shim",
            Path(__file__).resolve().parents[2] / "src" / "wetrain" / "dashboard.py",
        )
        shim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(shim)  # type: ignore[union-attr]

        assert shim.__doc__ is not None
        assert "shim" in shim.__doc__.lower()

    def test_shim_exports_match_subpackage(self) -> None:
        """Every symbol in ``__all__`` must be reachable on the shim module."""
        from wetrain import dashboard as shim_module
        from wetrain.dashboard import __all__ as subpackage_all

        for name in subpackage_all:
            assert hasattr(shim_module, name), f"shim missing export: {name}"
