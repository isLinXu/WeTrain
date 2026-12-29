"""Unit tests for PyTRIO + WeTrain multi-turn ReTool observation masking, sandbox, and per-turn stats."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

_EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))

from pytrio_retool.protocol import extract_python_code, grade_outcome_reward  # noqa: E402
from pytrio_retool.rollout import (  # noqa: E402
    MultiTurnTrajectory,
    TurnRecord,
    _append_segment,
    build_retool_datum_arrays,
    summarize_per_turn_metrics,
)
from pytrio_retool.sandbox import execute_python_async  # noqa: E402


def test_observation_tokens_strictly_zeroed_in_datum_arrays() -> None:
    # Prompt: 4 tokens (non-trainable)
    traj = MultiTurnTrajectory(
        full_tokens=[10, 11, 12, 13],
        token_logprobs=[0.0, 0.0, 0.0, 0.0],
        trainable_mask=[0, 0, 0, 0],
        reward=1.0,
        advantage=0.75,
    )
    # Turn 1 assistant (3 tokens, trainable)
    _append_segment(traj, [101, 102, 103], logprobs=[-0.2, -0.3, -0.4], trainable=True)
    # Turn 1 tool observation (4 tokens, MUST be zero-masked)
    _append_segment(traj, [201, 202, 203, 204], logprobs=None, trainable=False)
    # Turn 2 assistant final answer (2 tokens, trainable)
    _append_segment(traj, [301, 302], logprobs=[-0.1, -0.05], trainable=True)

    arrays = build_retool_datum_arrays(traj)
    mask = arrays["trainable_mask"]
    targets = arrays["target_tokens"]
    logprobs = arrays["logprobs"]
    advantages = arrays["advantages"]

    # Every masked position (prompt or observation) must have target=0, logprob=0.0, advantage=0.0.
    masked_idx = np.where(mask == 0)[0]
    assert len(masked_idx) == 3 + 4  # 3 shifted prompt tokens + 4 observation tokens
    assert np.all(targets[masked_idx] == 0)
    assert np.all(logprobs[masked_idx] == 0.0)
    assert np.all(advantages[masked_idx] == 0.0)

    # Every trainable assistant position must keep exact token, old logprob, and trajectory advantage.
    train_idx = np.where(mask == 1)[0]
    assert len(train_idx) == 3 + 2
    assert targets[train_idx].tolist() == [101, 102, 103, 301, 302]
    assert np.allclose(logprobs[train_idx], [-0.2, -0.3, -0.4, -0.1, -0.05])
    assert np.allclose(advantages[train_idx], [0.75] * 5)


def test_sandbox_strips_secrets_captures_stdout_and_enforces_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTRIO_API_KEY", "secret-should-not-leak")
    res_ok = asyncio.run(
        execute_python_async(
            "import os; print(2 + 3, os.environ.get('PYTRIO_API_KEY', 'STRIPPED'))",
            timeout_seconds=3.0,
        )
    )
    assert res_ok.status == "ok"
    assert "5 STRIPPED" in res_ok.stdout
    assert "secret-should-not-leak" not in res_ok.stdout

    res_timeout = asyncio.run(
        execute_python_async("import time; time.sleep(5)", timeout_seconds=0.3)
    )
    assert res_timeout.status == "timeout"
    assert "timed out" in res_timeout.stderr.lower()


def test_protocol_code_extraction_and_per_turn_success_metrics() -> None:
    assert extract_python_code("Think...\n<code>print(6 * 7)</code>") == "print(6 * 7)"
    assert extract_python_code("```python\nx = 1 + 2\nprint(x)\n```") == "x = 1 + 2\nprint(x)"
    assert grade_outcome_reward("Done: \\boxed{42}", "42") == (1.0, True, True)
    assert grade_outcome_reward("No box here", "42") == (-1.0, False, False)

    # 3 trajectories:
    # - traj A: solves on turn 1 (no code)
    # - traj B: turn 1 code ok -> solves on turn 2
    # - traj C: turn 1 code error -> turn 2 code ok -> fails on turn 3
    t_a = MultiTurnTrajectory(
        full_tokens=[1, 2],
        token_logprobs=[0.0, -0.1],
        trainable_mask=[0, 1],
        is_correct=True,
        has_valid_format=True,
        finished_turn=1,
        code_calls=0,
        turns=[TurnRecord(turn=1, assistant_tokens=1, triggered_code=False, finished_here=True, correct_here=True)],
    )
    t_b = MultiTurnTrajectory(
        full_tokens=[1, 2, 3, 4],
        token_logprobs=[0.0, -0.1, 0.0, -0.2],
        trainable_mask=[0, 1, 0, 1],
        is_correct=True,
        has_valid_format=True,
        finished_turn=2,
        code_calls=1,
        turns=[
            TurnRecord(turn=1, assistant_tokens=1, triggered_code=True, sandbox_status="ok", sandbox_latency=0.05),
            TurnRecord(turn=2, assistant_tokens=1, triggered_code=False, finished_here=True, correct_here=True),
        ],
    )
    t_c = MultiTurnTrajectory(
        full_tokens=[1, 2, 3, 4, 5, 6],
        token_logprobs=[0.0, -0.1, 0.0, -0.1, 0.0, -0.1],
        trainable_mask=[0, 1, 0, 1, 0, 1],
        is_correct=False,
        has_valid_format=True,
        finished_turn=3,
        code_calls=2,
        turns=[
            TurnRecord(turn=1, assistant_tokens=1, triggered_code=True, sandbox_status="error", sandbox_latency=0.04),
            TurnRecord(turn=2, assistant_tokens=1, triggered_code=True, sandbox_status="ok", sandbox_latency=0.06),
            TurnRecord(turn=3, assistant_tokens=1, triggered_code=False, finished_here=True, correct_here=False),
        ],
    )

    stats = summarize_per_turn_metrics([t_a, t_b, t_c], max_turns=6)
    assert stats["overall_accuracy"] == pytest.approx(2 / 3, abs=1e-3)
    assert stats["per_turn"][1]["finished"] == 1
    assert stats["per_turn"][1]["success_rate"] == 1.0
    assert stats["per_turn"][1]["cumulative_success_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert stats["per_turn"][2]["finished"] == 1
    assert stats["per_turn"][2]["success_rate"] == 1.0
    assert stats["per_turn"][2]["cumulative_success_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert stats["per_turn"][3]["finished"] == 1
    assert stats["per_turn"][3]["success_rate"] == 0.0
    assert stats["sandbox_total_calls"] == 3
    assert stats["sandbox_success_rate"] == pytest.approx(2 / 3, abs=1e-3)
    assert stats["sandbox_error_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert "PYTRIO_API_KEY" in os.environ or True
