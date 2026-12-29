"""Tool protocol, prompt rendering, and code-call parsing for ReTool Agentic RL.

Follows PyTRIO's ReTool best practices:
- Prompts instruct the model to emit executable Python inside ``<code>...</code>``
  blocks (with fallback parsing for fenced `` ```python ... ``` `` blocks) and
  put the final numerical answer inside ``\\boxed{...}``.
- Observation chunks are formatted deterministically so they can be appended to
  the exact sampled token stream without re-tokenizing prior assistant turns.
"""

from __future__ import annotations

import re
from typing import Any

RETOOL_SYSTEM_PROMPT = (
    "You are a mathematical problem-solving assistant with access to a local Python "
    "code interpreter. When computation helps, write Python code inside "
    "<code>...</code> tags and stop immediately after </code> so the interpreter can "
    "execute it and return stdout/stderr inside <observation>...</observation>. "
    "You may invoke the interpreter up to 6 turns. When ready, give your final "
    "numerical answer without units inside \\boxed{}."
)

CODE_TAG_RE = re.compile(r"<code>(.*?)</code>", re.DOTALL)
FENCED_PY_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")


def extract_python_code(text: str) -> str | None:
    """Extract the first executable Python block from a single assistant turn."""
    match = CODE_TAG_RE.search(text)
    if match is not None:
        code = match.group(1).strip()
        return code if code else None
    fence = FENCED_PY_RE.search(text)
    if fence is not None:
        code = fence.group(1).strip()
        return code if code else None
    return None


def extract_boxed_answer(text: str) -> str | None:
    """Return the last ``\\boxed{...}`` answer in ``text``, if present."""
    matches = BOXED_RE.findall(text)
    if not matches:
        return None
    return matches[-1].strip()


def normalize_answer(text: str) -> str:
    return text.replace(",", "").strip().rstrip(".")


def grade_outcome_reward(final_text: str, ground_truth: str) -> tuple[float, bool, bool]:
    """Outcome-only reward: ``+1.0`` if final ``\\boxed{}`` matches else ``-1.0``.

    Returns ``(reward, is_correct, has_valid_format)``.
    """
    extracted = extract_boxed_answer(final_text)
    if extracted is None:
        return -1.0, False, False
    correct = normalize_answer(extracted) == normalize_answer(ground_truth)
    return (1.0 if correct else -1.0), correct, True


def build_initial_prompt_tokens(tokenizer: Any, question: str) -> list[int]:
    """Render the initial chat-template prompt tokens for turn 1."""
    messages = [
        {"role": "system", "content": RETOOL_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    tokens = list(tokenizer.encode(prompt_text, add_special_tokens=False))
    if not tokens:
        raise ValueError("Rendered ReTool initial prompt is empty")
    return tokens


def format_observation_turn(stdout: str, stderr: str, *, status: str) -> str:
    """Format tool execution output to append directly after an assistant turn."""
    parts: list[str] = []
    if stdout.strip():
        parts.append(stdout.strip())
    if stderr.strip():
        parts.append(f"[stderr]\n{stderr.strip()}")
    if not parts:
        parts.append(f"[{status}: no output]")
    body = "\n".join(parts)
    return f"\n<observation>\n{body}\n</observation>\n"


def get_retool_stop_sequences(tokenizer: Any) -> list[str]:
    """Stop right after ``</code>`` (so we execute code immediately) or EOS."""
    candidates = ["</code>", getattr(tokenizer, "eos_token", None), "<|im_end|>"]
    return list(dict.fromkeys([tok for tok in candidates if tok]))
