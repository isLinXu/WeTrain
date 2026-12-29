"""Tests for the top-level wetrain.cli shim module."""

from __future__ import annotations

from pathlib import Path

import pytest


class TestCliShim:
    """Cover the thin re-export shim at ``wetrain/cli.py``."""

    def test_shim_imports_all_from_subpackage(self) -> None:
        """The shim must expose the same ``__all__`` as the sub-package."""
        from wetrain import cli as shim_module
        from wetrain.cli import __all__ as subpackage_all

        assert hasattr(shim_module, "__all__")
        assert shim_module.__all__ == subpackage_all

    def test_shim_imports_main(self) -> None:
        """``main`` must be importable through the shim."""
        from wetrain.cli import main

        assert callable(main)

    def test_shim_imports_build_parser(self) -> None:
        """``build_parser`` must be importable through the shim."""
        from wetrain.cli import build_parser

        assert callable(build_parser)

    def test_shim_main_returns_int(self) -> None:
        """Calling ``main`` with ``--help`` raises ``SystemExit(0)``."""
        from wetrain.cli import main

        with pytest.raises(SystemExit, match="0"):
            main(["--help"])

    def test_shim_module_has_docstring(self) -> None:
        """The shim module itself must carry a deprecation docstring."""
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "wetrain.cli_shim",
            Path(__file__).resolve().parents[2] / "src" / "wetrain" / "cli.py",
        )
        shim = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(shim)  # type: ignore[union-attr]

        assert shim.__doc__ is not None
        assert "shim" in shim.__doc__.lower()
