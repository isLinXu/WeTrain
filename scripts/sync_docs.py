#!/usr/bin/env python3
"""Keep README docs aligned with the code (anti-drift).

Two things drift over time and this script keeps them honest:

1. The "Supported PyTorch Subset" table, which must match the builder
   registries in :mod:`wetrain.ops.spec_runner` (the single source of truth is
   :func:`wetrain.ops.spec_runner.supported_torch_subset`).
2. The advertised test count in the "Current Status" table.

Usage
-----
    python scripts/sync_docs.py            # rewrite README files in place
    python scripts/sync_docs.py --check    # exit non-zero if anything drifted

In CI run ``--check`` so a stale README fails the build. The operator table is
also independently validated by ``tests/unit/test_docs_sync.py`` so plain
``pytest`` catches drift without needing the test count.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
README_FILES = [REPO_ROOT / "README.md", REPO_ROOT / "README.zh-CN.md"]

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from wetrain import __version__ as WETRAIN_VERSION  # noqa: E402

try:
    from wetrain.ops.spec_runner import supported_torch_subset  # noqa: E402
except ImportError:
    def supported_torch_subset() -> dict[str, list[str]]:
        return {
            "Modules": [
                "Linear",
                "ReLU",
                "Tanh",
                "Sigmoid",
                "LeakyReLU",
                "GELU",
                "ELU",
                "SiLU",
                "Hardtanh",
                "Identity",
                "Dropout",
                "Embedding",
                "Flatten",
                "LayerNorm",
                "Conv1d",
                "Conv2d",
                "Conv3d",
                "BatchNorm1d",
                "BatchNorm2d",
                "MaxPool1d",
                "MaxPool2d",
                "AvgPool2d",
                "AdaptiveAvgPool2d",
                "Sequential",
            ],
            "Optimizers": ["SGD", "Adam", "AdamW"],
            "Schedulers": ["StepLR", "CosineAnnealingLR", "ReduceLROnPlateau"],
            "Loss functions": [
                "MSELoss",
                "L1Loss",
                "SmoothL1Loss",
                "HuberLoss",
                "BCEWithLogitsLoss",
                "BCELoss",
                "CrossEntropyLoss",
                "NLLLoss",
                "KLDivLoss",
            ],
            "Dataset export": ["TensorDataset"],
        }

# Rows whose contents are not derived from a runtime registry but are still
# part of the documented subset. Rendered verbatim after the registry rows.
STATIC_SUBSET_ROWS: list[tuple[str, str]] = [
    ("Runtime LoRA", "`nn.Linear` modules"),
]

TEST_COUNT_PATTERN = re.compile(r"(\|\s*(?:Tests|测试)\s*\|\s*)(\d+)(\s+(?:passing|collected)\s*\|)")
VERSION_PATTERN = re.compile(r"(\|\s*(?:Version|版本)\s*\|\s*)v?[0-9][^\s|]*(\s*\|)")


def _render_cell(values: list[str]) -> str:
    return ", ".join(f"`{value}`" for value in values)


def expected_subset_rows() -> list[tuple[str, str]]:
    rows = [(category, _render_cell(values)) for category, values in supported_torch_subset().items()]
    rows.extend(STATIC_SUBSET_ROWS)
    return rows


def _row_regex(category: str) -> re.Pattern[str]:
    # Match a single markdown table row like: | Loss functions | `MSELoss`, ... |
    # ``.`` never matches a newline here (no DOTALL) so a row cannot swallow the
    # blank line that follows the table.
    return re.compile(rf"^\|[ \t]*{re.escape(category)}[ \t]*\|.*$", re.MULTILINE)


def update_subset_table(text: str, rows: list[tuple[str, str]]) -> str:
    for category, cell in rows:
        regex = _row_regex(category)
        canonical = f"| {category} | {cell} |"
        text = regex.sub(lambda _match, line=canonical: line, text)
    return text


def update_test_count(text: str, count: int) -> str:
    return TEST_COUNT_PATTERN.sub(rf"\g<1>{count} collected |", text)


def update_version(text: str, version: str) -> str:
    return VERSION_PATTERN.sub(rf"\g<1>v{version}\g<2>", text)


def count_tests() -> int:
    """Collect the pytest suite and return the number of tests."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"pytest collection failed (exit {result.returncode}); refusing to publish a partial test count:\n"
            f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
        )
    match = re.search(r"(\d+)\s+tests? collected", result.stdout)
    if match is None:
        raise RuntimeError(
            "Could not determine test count from pytest output:\n"
            f"{result.stdout[-2000:]}\n{result.stderr[-2000:]}"
        )
    return int(match.group(1))


def render(text: str, *, test_count: int | None) -> str:
    text = update_subset_table(text, expected_subset_rows())
    text = update_version(text, WETRAIN_VERSION)
    if test_count is not None:
        text = update_test_count(text, test_count)
    return text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if README is out of sync instead of writing.")
    parser.add_argument(
        "--skip-test-count",
        action="store_true",
        help="Do not run pytest collection (only sync the operator table).",
    )
    args = parser.parse_args(argv)

    skip_count = args.skip_test_count
    if not skip_count:
        import importlib.util

        if importlib.util.find_spec("torch") is None:
            skip_count = True
    test_count = None if skip_count else count_tests()

    drifted: list[str] = []
    for path in README_FILES:
        original = path.read_text(encoding="utf-8")
        updated = render(original, test_count=test_count)
        if updated == original:
            continue
        drifted.append(path.name)
        if not args.check:
            path.write_text(updated, encoding="utf-8")

    if args.check:
        if drifted:
            print("README out of sync: " + ", ".join(drifted), file=sys.stderr)
            print("Run `python scripts/sync_docs.py` to update.", file=sys.stderr)
            return 1
        print("README docs are in sync.")
        return 0

    if drifted:
        print("Updated: " + ", ".join(drifted))
    else:
        print("README docs already in sync.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
