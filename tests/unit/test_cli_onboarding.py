"""First-run CLI behavior with just the standard library available."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from wetrain.cli.helpers import load_workload_factory


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    src = Path(__file__).resolve().parents[2] / "src"
    return subprocess.run(
        [sys.executable, "-S", "-m", "wetrain", *args],
        env=dict(os.environ, PYTHONPATH=str(src), PYTHONIOENCODING="ascii"),
        capture_output=True,
        encoding="ascii",
        timeout=30,
    )


@pytest.mark.parametrize("args", [(), ("demo",), ("--help",), ("demo", "--help")])
def test_empty_commands_and_help_offer_a_first_run(args: tuple[str, ...]) -> None:
    result = run_cli(*args)
    result.check_returncode()
    assert "wetrain demo safety --clean" in result.stdout
    assert not result.stderr


def test_unknown_demo_still_fails() -> None:
    assert run_cli("demo", "typo").returncode == 2


def test_missing_server_dependencies_suggest_install() -> None:
    result = run_cli("serve")
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert 'python -m pip install "wetrain[server]"' in result.stderr


def test_factory_uses_final_colon_for_drive_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    # Exercise a real absolute path on Windows and a filename containing a drive prefix on POSIX.
    path = tmp_path / "workload.py" if os.name == "nt" else Path(r"C:\work\workload.py")
    path.write_text("def build(): return 17\n", encoding="utf-8")
    assert load_workload_factory(f"{path}:build")() == 17


def test_factory_supports_an_importable_package_in_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    package = tmp_path / "wetrain_cli_workload_example"
    package.mkdir()
    (package / "__init__.py").write_text("def build(): return 21\n", encoding="utf-8")
    assert load_workload_factory(f"{package.name}:build")() == 21
