"""Multi-turn code-interlaced rollout state machine and strict observation masking.

Key invariants (per ``SwanHubX/pytrio-skill`` ReTool reference):
1. Never decode and re-tokenize prior assistant turns; append exact sampled
   tokens directly so rollout old logprobs stay aligned 1:1 with training tokens.
2. Verify prefix continuity on every turn extension.
3. Build a single right-shifted ``trio.Datum`` per trajectory where every prompt
   and tool-observation token has:
   - ``target_tokens = 0``
   - ``logprobs = 0.0``
   - ``advantages = 0.0``
   Only assistant completion tokens receive nonzero weight / old logprobs /
   group-relative trajectory advantage.
4. Track per-turn success rates across turns ``1..max_turns``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .protocol import (
    build_initial_prompt_tokens,
    extract_python_code,
    format_observation_turn,
    grade_outcome_reward,
)
from .sandbox import execute_python_async


@dataclass
class TurnRecord:
    turn: int
    assistant_tokens: int
    triggered_code: bool
    sandbox_status: str | None = None  # "ok" | "error" | "timeout" | None
    sandbox_latency: float = 0.0
    observation_tokens: int = 0
    finished_here: bool = False
    correct_here: bool = False


@dataclass
class MultiTurnTrajectory:
    full_tokens: list[int]
    token_logprobs: list[float]
    trainable_mask: list[int]  # 1 = assistant token, 0 = prompt or tool observation token
    assistant_texts: list[str] = field(default_factory=list)
    turns: list[TurnRecord] = field(default_factory=list)
    reward: float = 0.0
    advantage: float = 0.0
    is_correct: bool = False
    has_valid_format: bool = False
    finished_turn: int = 1
    code_calls: int = 0

    @property
    def num_turns(self) -> int:
        return len(self.turns)

    @property
    def trainable_token_count(self) -> int:
        return sum(self.trainable_mask)

    @property
    def masked_token_count(self) -> int:
        return len(self.trainable_mask) - self.trainable_token_count


def _append_segment(
    traj: MultiTurnTrajectory,
    tokens: list[int],
    *,
    logprobs: list[float] | None,
    trainable: bool,
) -> None:
    """Append a token segment while verifying strict prefix continuity."""
    prev_len = len(traj.full_tokens)
    if trainable:
        if logprobs is None or len(logprobs) != len(tokens):
            raise ValueError("Trainable assistant segment requires 1:1 rollout logprobs")
        traj.full_tokens.extend(tokens)
        traj.token_logprobs.extend(float(lp) for lp in logprobs)
        traj.trainable_mask.extend([1] * len(tokens))
    else:
        traj.full_tokens.extend(tokens)
        traj.token_logprobs.extend([0.0] * len(tokens))
        traj.trainable_mask.extend([0] * len(tokens))

    if len(traj.full_tokens) != prev_len + len(tokens):
        raise RuntimeError("Prefix continuity check failed after segment append")
    if not (len(traj.full_tokens) == len(traj.token_logprobs) == len(traj.trainable_mask)):
        raise RuntimeError("Trajectory token/logprob/mask arrays out of sync")


async def _continue_single_trajectory(
    *,
    sampling_client: Any,
    tokenizer: Any,
    traj: MultiTurnTrajectory,
    first_turn_text: str,
    first_turn_tokens: list[int],
    first_turn_logprobs: list[float],
    ground_truth: str,
    sampling_params: Any,
    max_turns: int,
    sandbox_timeout: float,
    max_trajectory_tokens: int,
    trio_mod: Any,
) -> MultiTurnTrajectory:
    """Advance one trajectory from turn 1 up to ``max_turns``."""
    cur_text = first_turn_text
    cur_tokens = first_turn_tokens
    cur_logprobs = first_turn_logprobs

    for turn in range(1, max_turns + 1):
        _append_segment(traj, cur_tokens, logprobs=cur_logprobs, trainable=True)
        traj.assistant_texts.append(cur_text)

        # Normalize text if stop sequence "</code>" was stripped by the sampler.
        code_text = cur_text
        if "<code>" in code_text and "</code>" not in code_text:
            code_text = code_text + "</code>"
        code = extract_python_code(code_text)

        # If no code call or reached max_turns or trajectory budget, terminate here.
        if code is None or turn == max_turns or len(traj.full_tokens) >= max_trajectory_tokens:
            reward, is_correct, has_format = grade_outcome_reward(cur_text, ground_truth)
            traj.reward = reward
            traj.is_correct = is_correct
            traj.has_valid_format = has_format
            traj.finished_turn = turn
            traj.turns.append(
                TurnRecord(
                    turn=turn,
                    assistant_tokens=len(cur_tokens),
                    triggered_code=False,
                    finished_here=True,
                    correct_here=is_correct,
                )
            )
            return traj

        # Execute Python code in local sanitized subprocess and append masked observation.
        traj.code_calls += 1
        sb = await execute_python_async(code, timeout_seconds=sandbox_timeout)
        obs_str = format_observation_turn(sb.stdout, sb.stderr, status=sb.status)
        # Include closing </code> in the non-trainable observation bridge if sampler stripped it.
        if "<code>" in cur_text and "</code>" not in cur_text:
            obs_str = "</code>" + obs_str
        obs_tokens = list(tokenizer.encode(obs_str, add_special_tokens=False))
        _append_segment(traj, obs_tokens, logprobs=None, trainable=False)
        traj.turns.append(
            TurnRecord(
                turn=turn,
                assistant_tokens=len(cur_tokens),
                triggered_code=True,
                sandbox_status=sb.status,
                sandbox_latency=sb.latency_seconds,
                observation_tokens=len(obs_tokens),
                finished_here=False,
                correct_here=False,
            )
        )

        # Sample next assistant turn directly from exact token prefix (no re-tokenization).
        prefix_snapshot_len = len(traj.full_tokens)
        next_res = await sampling_client.sample_async(
            prompt=trio_mod.ModelInput.from_ints(traj.full_tokens),
            num_samples=1,
            sampling_params=sampling_params,
            return_text=True,
        )
        assert len(traj.full_tokens) == prefix_snapshot_len, "Prompt prefix mutated during sampling"
        seq = next_res.sequences[0]
        cur_tokens = list(seq.tokens)
        cur_logprobs = [float(v) for v in seq.logprobs]
        cur_text = seq.text if seq.text is not None else tokenizer.decode(cur_tokens, skip_special_tokens=True)

    return traj


async def run_retool_group(
    *,
    sampling_client: Any,
    tokenizer: Any,
    question: str,
    ground_truth: str,
    sampling_params: Any,
    group_size: int,
    max_turns: int,
    sandbox_timeout: float,
    max_trajectory_tokens: int,
    trio_mod: Any,
) -> list[MultiTurnTrajectory]:
    """Fork ``group_size`` trajectories on turn 1, then run remaining turns concurrently."""
    prompt_tokens = build_initial_prompt_tokens(tokenizer, question)

    # Turn 1: single batched sample_async call with num_samples=group_size.
    first_res = await sampling_client.sample_async(
        prompt=trio_mod.ModelInput.from_ints(prompt_tokens),
        num_samples=group_size,
        sampling_params=sampling_params,
        return_text=True,
    )

    tasks = []
    for seq in first_res.sequences:
        traj = MultiTurnTrajectory(
            full_tokens=list(prompt_tokens),
            token_logprobs=[0.0] * len(prompt_tokens),
            trainable_mask=[0] * len(prompt_tokens),
        )
        t_tokens = list(seq.tokens)
        t_logprobs = [float(v) for v in seq.logprobs]
        t_text = seq.text if seq.text is not None else tokenizer.decode(t_tokens, skip_special_tokens=True)
        tasks.append(
            _continue_single_trajectory(
                sampling_client=sampling_client,
                tokenizer=tokenizer,
                traj=traj,
                first_turn_text=t_text,
                first_turn_tokens=t_tokens,
                first_turn_logprobs=t_logprobs,
                ground_truth=ground_truth,
                sampling_params=sampling_params,
                max_turns=max_turns,
                sandbox_timeout=sandbox_timeout,
                max_trajectory_tokens=max_trajectory_tokens,
                trio_mod=trio_mod,
            )
        )

    trajectories: list[MultiTurnTrajectory] = await asyncio.gather(*tasks)

    # Group-relative advantage computed only after all trajectories in the group finish.
    mean_reward = sum(t.reward for t in trajectories) / max(1, len(trajectories))
    for t in trajectories:
        t.advantage = t.reward - mean_reward
    return trajectories


def build_retool_datum_arrays(traj: MultiTurnTrajectory) -> dict[str, np.ndarray]:
    """Build strictly right-shifted arrays with prompt & observation tokens zero-masked.

    For every position ``i`` predicting ``full_tokens[i + 1]``:
    - If ``trainable_mask[i + 1] == 0`` (prompt or tool observation token):
      ``target_tokens[i] = 0``, ``logprobs[i] = 0.0``, ``advantages[i] = 0.0``.
    - If ``trainable_mask[i + 1] == 1`` (assistant token):
      ``target_tokens[i] = full_tokens[i + 1]``,
      ``logprobs[i] = token_logprobs[i + 1]``,
      ``advantages[i] = traj.advantage``.
    """
    if len(traj.full_tokens) < 2:
        raise ValueError("Trajectory must contain at least 2 tokens")

    input_tokens = np.asarray(traj.full_tokens[:-1], dtype=np.int64)
    shifted_targets = traj.full_tokens[1:]
    shifted_logprobs = traj.token_logprobs[1:]
    shifted_mask = traj.trainable_mask[1:]

    target_tokens = np.asarray(
        [tok if m == 1 else 0 for tok, m in zip(shifted_targets, shifted_mask, strict=True)],
        dtype=np.int64,
    )
    logprobs = np.asarray(
        [lp if m == 1 else 0.0 for lp, m in zip(shifted_logprobs, shifted_mask, strict=True)],
        dtype=np.float32,
    )
    advantages = np.asarray(
        [traj.advantage if m == 1 else 0.0 for m in shifted_mask],
        dtype=np.float32,
    )
    return {
        "input_tokens": input_tokens,
        "target_tokens": target_tokens,
        "logprobs": logprobs,
        "advantages": advantages,
        "trainable_mask": np.asarray(shifted_mask, dtype=np.int8),
    }


def build_retool_datum(traj: MultiTurnTrajectory, trio_mod: Any) -> Any:
    """Construct a PyTRIO ``Datum`` for ``importance_sampling`` / ``ppo`` loss."""
    arrays = build_retool_datum_arrays(traj)
    return trio_mod.Datum(
        model_input=trio_mod.ModelInput.from_ints(arrays["input_tokens"].tolist()),
        loss_fn_inputs={
            "target_tokens": arrays["target_tokens"],
            "logprobs": arrays["logprobs"],
            "advantages": arrays["advantages"],
        },
    )


def summarize_per_turn_metrics(
    trajectories: list[MultiTurnTrajectory],
    *,
    max_turns: int,
) -> dict[str, Any]:
    """Compute per-turn success rates, cumulative success rates, and sandbox stats."""
    total = max(1, len(trajectories))
    per_turn: dict[int, dict[str, float | int]] = {}
    cum_correct = 0

    total_sandbox_calls = 0
    total_sandbox_ok = 0
    total_sandbox_err = 0
    total_sandbox_timeout = 0
    sandbox_latencies: list[float] = []

    for turn_idx in range(1, max_turns + 1):
        reached = 0
        finished = 0
        correct = 0
        sb_calls = 0
        sb_ok = 0

        for traj in trajectories:
            if len(traj.turns) >= turn_idx:
                reached += 1
                rec = traj.turns[turn_idx - 1]
                if rec.triggered_code:
                    sb_calls += 1
                    total_sandbox_calls += 1
                    sandbox_latencies.append(rec.sandbox_latency)
                    if rec.sandbox_status == "ok":
                        sb_ok += 1
                        total_sandbox_ok += 1
                    elif rec.sandbox_status == "timeout":
                        total_sandbox_timeout += 1
                    else:
                        total_sandbox_err += 1
                if rec.finished_here:
                    finished += 1
                    if rec.correct_here:
                        correct += 1

        cum_correct += correct
        per_turn[turn_idx] = {
            "reached": reached,
            "finished": finished,
            "correct": correct,
            "success_rate": round(correct / finished, 4) if finished > 0 else 0.0,
            "cumulative_success_rate": round(cum_correct / total, 4),
            "sandbox_calls": sb_calls,
            "sandbox_success_rate": round(sb_ok / sb_calls, 4) if sb_calls > 0 else 0.0,
        }

    return {
        "total_trajectories": len(trajectories),
        "overall_accuracy": round(sum(1 for t in trajectories if t.is_correct) / total, 4),
        "valid_format_rate": round(sum(1 for t in trajectories if t.has_valid_format) / total, 4),
        "mean_turns": round(sum(t.num_turns for t in trajectories) / total, 3),
        "mean_code_calls": round(sum(t.code_calls for t in trajectories) / total, 3),
        "sandbox_total_calls": total_sandbox_calls,
        "sandbox_success_rate": round(total_sandbox_ok / total_sandbox_calls, 4) if total_sandbox_calls > 0 else 0.0,
        "sandbox_error_rate": round(total_sandbox_err / total_sandbox_calls, 4) if total_sandbox_calls > 0 else 0.0,
        "sandbox_timeout_rate": round(total_sandbox_timeout / total_sandbox_calls, 4) if total_sandbox_calls > 0 else 0.0,
        "sandbox_mean_latency_s": round(sum(sandbox_latencies) / len(sandbox_latencies), 4) if sandbox_latencies else 0.0,
        "per_turn": per_turn,
    }
