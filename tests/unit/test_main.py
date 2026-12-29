"""Tests for wetrain.__main__ entry point."""

from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest


class TestMainEntryPoint:
    """Cover ``python -m wetrain`` execution paths."""

    def _clear_main_module(self) -> None:
        """Remove ``wetrain.__main__`` from ``sys.modules`` so the guard runs fresh."""
        sys.modules.pop("wetrain.__main__", None)

    def test_module_execution_invokes_cli_main(self) -> None:
        """Importing ``wetrain.__main__`` with ``__name__ == '__main__'``
        must delegate to ``wetrain.cli.main`` and raise ``SystemExit``.
        """
        self._clear_main_module()
        with patch("wetrain.cli.main", return_value=42) as mock_main:
            with pytest.raises(SystemExit, match="42"):
                runpy.run_module("wetrain", run_name="__main__")

            mock_main.assert_called_once_with()

    def test_module_execution_zero_exit(self) -> None:
        """A zero exit code from ``main`` produces ``SystemExit(0)``."""
        self._clear_main_module()
        with patch("wetrain.cli.main", return_value=0) as mock_main:
            with pytest.raises(SystemExit, match="0"):
                runpy.run_module("wetrain", run_name="__main__")

            mock_main.assert_called_once_with()

    def test_subprocess_module_run_help(self) -> None:
        """``python -m wetrain --help`` must return 0 and print usage."""
        result = subprocess.run(
            [sys.executable, "-m", "wetrain", "--help"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[2],
        )
        assert result.returncode == 0
        assert "usage: wetrain" in result.stdout

    def test_subprocess_module_run_invalid_subcommand(self) -> None:
        """An unknown subcommand must yield a non-zero exit code."""
        result = subprocess.run(
            [sys.executable, "-m", "wetrain", "nonexistent-subcommand"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[2],
        )
        assert result.returncode != 0

    def test_subprocess_module_reports_package_version(self) -> None:
        """The module CLI exposes the same version as the Python package."""
        import wetrain

        result = subprocess.run(
            [sys.executable, "-m", "wetrain", "--version"],
            capture_output=True,
            text=True,
            cwd=Path(__file__).resolve().parents[2],
            check=False,
        )
        assert result.returncode == 0
        assert result.stdout.strip() == f"wetrain {wetrain.__version__}"
