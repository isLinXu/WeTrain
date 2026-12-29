"""Credential-stripped local Python sandbox verifier for MBPP Code RLVR.

Extracts the generated Python code from a model completion and executes the
official MBPP ``test_imports`` + ``test_list`` assertions in an isolated child
process with strict timeout and stripped environment variables.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import Any

_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_DEF_NAME_RE = re.compile(r"assert\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(")


def extract_python_code(response: str) -> str:
    """Extract the last fenced Python block, or fall back to raw ``def`` code."""
    matches = _FENCE_RE.findall(response)
    if matches:
        return matches[-1].strip()
    idx = response.find("def ")
    if idx >= 0:
        return response[idx:].strip()
    return response.strip()


def infer_entry_function(test_list: list[str]) -> str | None:
    """Infer the expected function name from the first MBPP assertion."""
    for stmt in test_list:
        m = _DEF_NAME_RE.search(stmt)
        if m:
            return m.group(1)
    return None


def _safe_env() -> dict[str, str]:
    """Return a minimal environment with all API keys and secrets stripped."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }


def verify(
    response: str,
    ground_truth: str,
    prompt: str = "",
    metadata: dict[str, Any] | None = None,
    *,
    timeout_seconds: float = 2.0,
) -> float:
    """Execute generated code against MBPP unit tests; return ``1.0`` iff all pass."""
    del prompt
    code = extract_python_code(response)
    if not code:
        return 0.0

    test_imports: list[str] = []
    test_list: list[str] = []
    test_script: str = ""
    entry_point: str = ""
    prompt_prefix: str = ""
    if isinstance(metadata, dict):
        raw_imports = metadata.get("test_imports", [])
        raw_tests = metadata.get("test_list", [])
        if isinstance(raw_imports, list):
            test_imports = [str(x) for x in raw_imports]
        if isinstance(raw_tests, list):
            test_list = [str(x) for x in raw_tests]
        test_script = str(metadata.get("test_script", "") or "")
        entry_point = str(metadata.get("entry_point", "") or "")
        prompt_prefix = str(metadata.get("prompt_prefix", "") or "")

    if test_script and entry_point:
        # HumanEval mode: if model returned only function body or full function, handle both.
        if f"def {entry_point}" in code:
            full_code = code
        else:
            full_code = f"{prompt_prefix}\n{code}"
        script = f"from typing import *\nimport math\n{full_code}\n\n{test_script}\ncheck({entry_point})\n"
    else:
        if not test_list and ground_truth:
            test_list = [line for line in ground_truth.splitlines() if line.strip()]
        if not test_list:
            return 0.0
        script = "\n".join([*test_imports, code, "", *test_list])
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=_safe_env(),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 0.0
    except Exception:
        return 0.0
    return 1.0 if proc.returncode == 0 else 0.0
