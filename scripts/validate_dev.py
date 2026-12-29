#!/usr/bin/env python3
"""Run local development quality gates before opening a PR.

This script mirrors the CI pipeline and adds a fast path for day-to-day work.

Usage
-----
    python scripts/validate_dev.py              # fast gate: lint, mypy, unit tests, docs
    python scripts/validate_dev.py --foreign    # also verify foreign trainer endpoints
    python scripts/validate_dev.py --full       # full pytest + foreign trainer endpoints
    python scripts/validate_dev.py --skip-tests

Recommended setup::

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e ".[dev]"
    pip install numpy
    pip install torch --index-url https://download.pytorch.org/whl/cpu

Type checking targets the running interpreter. CI checks the supported Python
versions separately, including the minimum supported version (3.10).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_step(label: str, cmd: list[str]) -> int:
    print(f"\n==> {label}")
    print(f"    {' '.join(cmd)}")
    started = time.perf_counter()
    result = subprocess.run(cmd, cwd=REPO_ROOT)
    elapsed = time.perf_counter() - started
    status = "OK" if result.returncode == 0 else "FAIL"
    print(f"    [{status}] {elapsed:.1f}s")
    return result.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run the full pytest suite.")
    parser.add_argument("--skip-tests", action="store_true", help="Skip pytest (lint/mypy/docs only).")
    parser.add_argument(
        "--foreign",
        action="store_true",
        help="Also run scripts/verify_foreign_trainers.py (foreign framework endpoints).",
    )
    args = parser.parse_args(argv)

    python = sys.executable
    pytest_launcher = Path(python).with_name("pytest")
    pytest_command = [str(pytest_launcher)] if pytest_launcher.exists() else [python, "-m", "pytest"]
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}"
    steps: list[tuple[str, list[str]]] = [
        ("ruff", [python, "-m", "ruff", "check", "src"]),
        (f"mypy (Python {python_version})", [python, "-m", "mypy", "src", "--python-version", python_version]),
    ]

    if not args.skip_tests:
        if args.full:
            steps.append(
                (
                    "pytest (full)",
                    [*pytest_command, "-q", "--benchmark-disable", str(REPO_ROOT / "tests")],
                )
            )
        else:
            steps.append(
                (
                    "pytest (fast)",
                    [
                        *pytest_command,
                        "-q",
                        f"--ignore={REPO_ROOT / 'tests' / 'benchmark'}",
                        "-m",
                        "not integration",
                        str(REPO_ROOT / "tests"),
                    ],
                )
            )

    steps.append(("docs sync", [python, "scripts/sync_docs.py", "--check"]))

    # --full implies foreign endpoint smoke; --foreign enables it on the fast path.
    if args.foreign or args.full:
        steps.append(("foreign trainers", [python, "scripts/verify_foreign_trainers.py"]))

    failures: list[str] = []
    for label, cmd in steps:
        if run_step(label, cmd) != 0:
            failures.append(label)

    print()
    if failures:
        print("Validation failed:", ", ".join(failures))
        return 1

    print("All development checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
