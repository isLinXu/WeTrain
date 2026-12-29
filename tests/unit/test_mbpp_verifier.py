"""Unit tests for the credential-stripped MBPP Code RLVR sandbox verifier."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_CODE_RL_DIR = Path(__file__).resolve().parents[2] / "examples" / "pytrio_code_rl"
if str(_CODE_RL_DIR) not in sys.path:
    sys.path.insert(0, str(_CODE_RL_DIR))

from mbpp_verifier import extract_python_code, infer_entry_function, verify  # noqa: E402


def test_mbpp_verifier_pass_fail_timeout_and_secret_stripping() -> None:
    tests = ['assert add_two(2, 3) == 5', 'assert add_two(-1, 1) == 0']
    assert infer_entry_function(tests) == "add_two"

    good_resp = "Here is the solution:\n```python\ndef add_two(a, b):\n    return a + b\n```"
    assert "def add_two" in extract_python_code(good_resp)
    assert verify(good_resp, "", metadata={"test_list": tests}) == 1.0

    bad_resp = "```python\ndef add_two(a, b):\n    return a - b\n```"
    assert verify(bad_resp, "", metadata={"test_list": tests}) == 0.0

    loop_resp = "```python\ndef add_two(a, b):\n    while True:\n        pass\n```"
    assert verify(loop_resp, "", metadata={"test_list": tests}, timeout_seconds=0.3) == 0.0

    # Verify secrets in parent env are strictly stripped inside the child sandbox.
    os.environ["PYTRIO_API_KEY"] = "secret_dummy_value"
    try:
        exfil_resp = (
            "```python\nimport os\ndef add_two(a, b):\n"
            "    assert 'PYTRIO_API_KEY' not in os.environ\n    return a + b\n```"
        )
        assert verify(exfil_resp, "", metadata={"test_list": tests}) == 1.0
    finally:
        os.environ.pop("PYTRIO_API_KEY", None)


def test_humaneval_check_candidate_sandbox_mode() -> None:
    test_script = "def check(candidate):\n    assert candidate([1.0, 2.0, 2.05], 0.1) is True\n    assert candidate([1.0, 2.0, 3.0], 0.1) is False\n"
    prompt_prefix = "from typing import List\ndef has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
    good_resp = (
        "```python\n"
        "from typing import List\n"
        "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        "    for i, a in enumerate(numbers):\n"
        "        for j, b in enumerate(numbers):\n"
        "            if i != j and abs(a - b) < threshold:\n"
        "                return True\n"
        "    return False\n"
        "```"
    )
    meta = {"test_script": test_script, "entry_point": "has_close_elements", "prompt_prefix": prompt_prefix}
    assert verify(good_resp, "has_close_elements", metadata=meta) == 1.0
    assert verify("```python\ndef has_close_elements(n, t): return False\n```", "has_close_elements", metadata=meta) == 0.0
