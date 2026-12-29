"""Shared GSM8K formatting, answer extraction, and veRL helper utilities."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

SYSTEM_PROMPT = (
    "Solve the math problem step by step. "
    "At the end, write the final numeric answer on its own line as '#### <number>'."
)

_NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_answer(text: str) -> str | None:
    if "####" in text:
        tail = text.split("####")[-1]
        m = _NUM_RE.search(tail)
        if m:
            return m.group(0).replace(",", "").rstrip(".")
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        m = _NUM_RE.search(boxed[-1])
        if m:
            return m.group(0).replace(",", "").rstrip(".")
    nums = _NUM_RE.findall(text)
    if nums:
        return nums[-1].replace(",", "").rstrip(".")
    return None


def same_number(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
    except ValueError:
        return a.strip() == b.strip()


def gold_answer(answer_field: str) -> str:
    return answer_field.split("####")[-1].strip().replace(",", "")


def format_prompt(tokenizer: Any, question: str) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class DummyActorConfig:
    """Minimal ActorConfig-compatible shim for ``verl.compute_policy_loss_vanilla``."""

    clip_ratio: float = 0.2
    clip_ratio_low: float = 0.2
    clip_ratio_high: float = 0.2
    clip_ratio_c: float = 3.0
    loss_agg_mode: str = "token-mean"
    use_kl_loss: bool = False
    kl_loss_coef: float = 0.01
    kl_loss_type: str = "low_var_kl"
    global_batch_info: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.global_batch_info is None:
            self.global_batch_info = {}

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def compute_token_logprobs(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    prompt_len: int,
    *,
    micro_batch_size: int = 4,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    all_logps: list[torch.Tensor] = []
    all_masks: list[torch.Tensor] = []
    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    with ctx:
        for i in range(0, input_ids.shape[0], micro_batch_size):
            mb_ids = input_ids[i : i + micro_batch_size]
            mb_mask = attention_mask[i : i + micro_batch_size]
            logits = model(input_ids=mb_ids, attention_mask=mb_mask).logits
            shift_logits = logits[:, prompt_len - 1 : -1, :].float()
            shift_targets = mb_ids[:, prompt_len:]
            log_probs = F.log_softmax(shift_logits, dim=-1)
            tok_logp = log_probs.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)
            resp_mask = mb_mask[:, prompt_len:].to(tok_logp.dtype)
            all_logps.append(tok_logp)
            all_masks.append(resp_mask)
    return torch.cat(all_logps, dim=0), torch.cat(all_masks, dim=0)


@torch.no_grad()
def evaluate_gsm8k(
    model: Any,
    tokenizer: Any,
    eval_items: list[tuple[str, str]],
    *,
    max_new_tokens: int = 384,
    batch_size: int = 32,
) -> dict[str, Any]:
    model.eval()
    correct = 0
    total_tokens = 0
    truncated = 0
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    device = next(model.parameters()).device
    for i in range(0, len(eval_items), batch_size):
        chunk = eval_items[i : i + batch_size]
        enc = tokenizer(
            [x[0] for x in chunk], return_tensors="pt", padding=True, truncation=True, max_length=512
        ).to(device)
        plen = enc["input_ids"].shape[1]
        out = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_id,
            eos_token_id=eos_id,
            use_cache=True,
        )
        gen_ids = out[:, plen:]
        for j, (_, g) in enumerate(chunk):
            row = gen_ids[j].tolist()
            length = len(row)
            hit_eos = False
            for k, tok in enumerate(row):
                if tok == eos_id or tok == pad_id:
                    length = k + 1 if tok == eos_id else k
                    hit_eos = tok == eos_id
                    break
            if not hit_eos and length >= max_new_tokens:
                truncated += 1
            total_tokens += length
            text = tokenizer.decode(row[:length], skip_special_tokens=True)
            if same_number(extract_answer(text), g):
                correct += 1
    n = len(eval_items)
    return {
        "accuracy": correct / max(n, 1),
        "correct": correct,
        "total": n,
        "mean_tokens": total_tokens / max(n, 1),
        "truncation_rate": truncated / max(n, 1),
    }


def pack_curriculum_batch(
    curriculum: Any,
    pool_ids: list[str],
    *,
    budget: int,
    fixed_g: int | None = None,
) -> list[tuple[str, int]]:
    plans = curriculum.select_batch(pool_ids, batch_size=len(pool_ids))
    chosen: list[tuple[str, int]] = []
    used = 0
    for plan in plans:
        g = fixed_g if fixed_g is not None else int(plan.group_size)
        if used + g <= budget:
            chosen.append((plan.problem_id, g))
            used += g
        elif budget - used >= 2:
            chosen.append((plan.problem_id, budget - used))
            used = budget
        if used >= budget:
            break
    return chosen


def set_optimizer_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = lr


__all__ = [
    "SYSTEM_PROMPT",
    "DummyActorConfig",
    "compute_token_logprobs",
    "evaluate_gsm8k",
    "extract_answer",
    "format_prompt",
    "gold_answer",
    "pack_curriculum_batch",
    "same_number",
    "set_optimizer_lr",
    "set_seed",
]
