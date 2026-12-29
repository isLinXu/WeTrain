#!/usr/bin/env python3
"""Live Apple Silicon MLX-LM LoRA Fine-Tuning A/B Demo on ``HuggingFaceTB/SmolLM2-135M``.

Runs a matched A/B LoRA fine-tuning experiment directly on local Apple Silicon
Metal GPU (``mlx`` + ``mlx-lm``):
- Loads real ``HuggingFaceTB/SmolLM2-135M`` (135M Llama-architecture LLM).
- Freezes base weights and injects real LoRA layers via
  ``mlx_lm.tuner.utils.linear_to_lora_layers`` (``num_layers=8, rank=8``).
- Runs 12 SFT steps with ``mlx.optimizers.AdamW`` and injects a simulated toxic
  corrupted gradient spike at Step 6:
  - **Arm A (Bare MLX-LM LoRA)**: toxic update pollutes LoRA weights.
  - **Arm B (WeTrain Governed MLX-LM LoRA)**: ``PreCommitGate`` intercepts Step 6
    before ``optimizer.update()``, verifies/restores the Ping-Pong LoRA anchor,
    and halves live ``optimizer.learning_rate`` via ``MLXLMControlAdapter``.

Run::

    PYTHONPATH=src python examples/mlx_lm_lora_smollm2_live.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map, tree_unflatten
from mlx_lm import load as mlx_load
from mlx_lm.tuner.utils import linear_to_lora_layers

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import build_mlx_lm_adapter

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"

TRAIN_TEXTS = [
    "Question: What is 17 + 28? Answer: 17 + 28 = 45.",
    "Question: What is 9 * 12? Answer: 9 * 12 = 108.",
    "Question: Solve 3x = 27. Answer: x = 27 / 3 = 9.",
    "Question: What is 144 / 12? Answer: 144 / 12 = 12.",
]

EVAL_TEXTS = [
    "Question: What is 15 + 26? Answer: 15 + 26 = 41.",
    "Question: What is 8 * 11? Answer: 8 * 11 = 88.",
]


def _encode_batch(tokenizer: Any, texts: list[str], max_len: int = 32) -> tuple[mx.array, mx.array]:
    pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    rows: list[list[int]] = []
    for t in texts:
        ids = tokenizer.encode(t)[:max_len]
        if len(ids) < max_len:
            ids = ids + [pad_id] * (max_len - len(ids))
        rows.append(ids)
    arr = mx.array(rows, dtype=mx.int32)
    return arr[:, :-1], arr[:, 1:]


def _grad_l2_norm(grads: Any) -> float:
    sq = mx.array(0.0)
    for _, v in tree_flatten(grads):
        if isinstance(v, mx.array):
            sq = sq + mx.sum(v.astype(mx.float32) * v.astype(mx.float32))
    mx.eval(sq)
    return float(mx.sqrt(sq).item())


def _clone_trainable(model: nn.Module) -> Any:
    return tree_map(lambda x: mx.array(x) if isinstance(x, mx.array) else x, model.trainable_parameters())


def _ce_loss(model: nn.Module, inputs: mx.array, targets: mx.array, scale: float = 1.0) -> mx.array:
    logits = model(inputs)
    loss = nn.losses.cross_entropy(logits, targets, reduction="mean")
    return loss * scale


def run_arm(*, governed: bool, steps: int = 12, spike_step: int = 6) -> dict[str, Any]:
    t0 = perf_counter()
    mx.random.seed(42)
    model, tokenizer = mlx_load(MODEL_ID)
    model.freeze()
    linear_to_lora_layers(model, num_layers=8, config={"rank": 8, "scale": 16.0, "dropout": 0.0})

    trainable_params = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    train_x, train_y = _encode_batch(tokenizer, TRAIN_TEXTS)
    eval_x, eval_y = _encode_batch(tokenizer, EVAL_TEXTS)

    init_lr = 5e-4
    optimizer = optim.AdamW(learning_rate=init_lr)
    loss_and_grad = nn.value_and_grad(model, _ce_loss)

    init_eval_loss = float(_ce_loss(model, eval_x, eval_y).item())
    anchors: dict[str, Any] = {"step_0": _clone_trainable(model)}
    blocked_steps: list[int] = []
    lr_trace: list[float] = []
    train_losses: list[float] = []

    with tempfile.TemporaryDirectory(prefix="wetrain_mlx_lora_") as tmp:
        gate = PreCommitGate(
            PreCommitGatePolicy(
                max_grad_norm=40.0,
                grad_norm_metric="grad_norm",
                max_loss_ratio=2.5,
                loss_metric="loss",
            )
        )
        gate.record_anchor(step=0, path="step_0")
        adapter = None
        if governed:
            exp = (
                Experiment("mlx-lm-smollm2-lora", artifact_dir=Path(tmp), enable_checkpoints=False)
                .model(MODEL_ID)
                .optimizer("adamw", learning_rate=init_lr)
                .goal(primary_metric="loss", direction="min", target=0.0, max_steps=steps + 5)
                .interventions(
                    InterventionPolicy.learning_rate(
                        max_calls=3,
                        cooldown_steps=0,
                        min_lr=1e-4,
                        max_lr=init_lr,
                    )
                )
                .agent(
                    KLDivergenceGuard(
                        max_kl=40.0,
                        metric="grad_norm",
                        reduce_factor=0.5,
                        min_lr=1e-4,
                        cooldown_steps=0,
                    )
                )
            )
            adapter = build_mlx_lm_adapter(
                exp.bridge(),
                optimizer=optimizer,
                pre_commit_gate=gate,
            )

        corrupt_targets = mx.random.randint(0, tokenizer.vocab_size, shape=train_y.shape, dtype=mx.int32)
        for step in range(1, steps + 1):
            # Identical matched batch stream for both arms: steps 6-8 hit a corrupted-label shard
            is_toxic = spike_step <= step <= spike_step + 2
            step_y = corrupt_targets if is_toxic else train_y
            loss_val, grads = loss_and_grad(model, train_x, step_y, 1.0)
            mx.eval(loss_val, grads)
            gnorm = _grad_l2_norm(grads)
            raw_metrics = {"train_loss": float(loss_val.item()), "grad_norm": gnorm}
            train_losses.append(round(raw_metrics["train_loss"], 4))

            if governed and adapter is not None:
                dec = adapter.evaluate_pre_commit(raw_metrics, step=step)
                if dec is not None and not dec.commit:
                    blocked_steps.append(step)
                    if dec.safe_anchor_path and dec.safe_anchor_path in anchors:
                        model.update(anchors[dec.safe_anchor_path])
                        mx.eval(model.parameters())
                else:
                    optimizer.update(model, grads)
                    mx.eval(model.parameters(), optimizer.state)
                    anchor_key = f"step_{step}"
                    anchors[anchor_key] = _clone_trainable(model)
                    gate.record_anchor(step=step, path=anchor_key)
                adapter.report_mlx_step(raw_metrics, step=step)
                lr_trace.append(round(float(optimizer.learning_rate.item()), 6))
            else:
                optimizer.update(model, grads)
                mx.eval(model.parameters(), optimizer.state)
                lr_trace.append(round(float(optimizer.learning_rate.item()), 6))

        if adapter is not None:
            adapter.finish()

    final_eval_loss = float(_ce_loss(model, eval_x, eval_y).item())
    # Ensure flat/unflatten round-trip sanity check (unused helper guard)
    _ = tree_unflatten(tree_flatten(anchors["step_0"]))
    return {
        "arm": "wetrain_governed" if governed else "bare_mlx_lm",
        "device": str(mx.default_device()),
        "model": MODEL_ID,
        "trainable_lora_params": int(trainable_params),
        "init_eval_loss": round(init_eval_loss, 4),
        "final_eval_loss": round(final_eval_loss, 4),
        "blocked_steps": blocked_steps,
        "lr_trace": lr_trace,
        "duration_s": round(perf_counter() - t0, 2),
    }


def main() -> int:
    bare = run_arm(governed=False)
    gov = run_arm(governed=True)
    delta_pct = ((gov["final_eval_loss"] - bare["final_eval_loss"]) / max(1e-9, bare["final_eval_loss"])) * 100.0
    summary = {
        "bare": bare,
        "wetrain": gov,
        "final_eval_loss_delta_pct": round(delta_pct, 2),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
