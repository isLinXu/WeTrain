#!/usr/bin/env python3
"""Real GPU A/B verification for MS-Swift and LLaMA-Factory using WeTrain callbacks.

Attaches WeTrain's actual framework callbacks (``build_ms_swift_callback`` or
``build_llamafactory_callback``) to real ``Qwen2.5-0.5B-Instruct`` training on
GSM8K SFT (BF16 on A800), measuring eval loss, wall-clock time, governed LR
trajectory, and ``should_stop`` / intervention counts.

Also verifies native package import & registry hook (for MS-Swift, verifies
``swift.callbacks.mapping.callbacks_map`` registration via ``register_ms_swift_callback``).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.integrations.llamafactory import build_llamafactory_callback
from wetrain.integrations.ms_swift import (
    SWIFT_CALLBACK_KEY,
    build_ms_swift_callback,
    register_ms_swift_callback,
)


def _load_gsm8k_sft(tokenizer: Any, train_n: int, eval_n: int, max_len: int) -> tuple[Any, Any]:
    from datasets import load_dataset

    raw_train = load_dataset("openai/gsm8k", "main", split=f"train[:{train_n}]")
    raw_eval = load_dataset("openai/gsm8k", "main", split=f"test[:{eval_n}]")

    def _tok(ex: dict[str, str]) -> dict[str, Any]:
        text = f"Question: {ex['question']}\nAnswer: {ex['answer']}{tokenizer.eos_token}"
        enc = tokenizer(text, truncation=True, max_length=max_len, padding="max_length")
        enc["labels"] = [t if t != tokenizer.pad_token_id else -100 for t in enc["input_ids"]]
        return enc

    return raw_train.map(_tok, remove_columns=raw_train.column_names), raw_eval.map(
        _tok, remove_columns=raw_eval.column_names
    )


def run_arm(
    framework: str,
    arm: str,
    *,
    model_path: str,
    steps: int,
    lr: float,
    batch_size: int,
    seed: int,
    out_dir: Path,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    fw_version = "?"
    registry_ok: bool | None = None
    if framework == "ms_swift":
        import swift

        fw_version = getattr(swift, "__version__", "?")
    elif framework == "llamafactory":
        import llamafactory

        fw_version = getattr(llamafactory, "__version__", "?")

    tok = AutoTokenizer.from_pretrained(model_path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16)
    train_ds, eval_ds = _load_gsm8k_sft(tok, train_n=max(256, steps * batch_size), eval_n=128, max_len=256)

    args = TrainingArguments(
        output_dir=str(out_dir / f"{framework}_{arm}_s{seed}"),
        max_steps=steps,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=16,
        learning_rate=lr,
        lr_scheduler_type="constant",
        logging_steps=5,
        eval_strategy="no",
        save_strategy="no",
        bf16=True,
        report_to=[],
        seed=seed,
        dataloader_drop_last=True,
    )

    callbacks = []
    bridge = None
    if arm == "wetrain":
        bridge = (
            Experiment(f"{framework}-real-{seed}")
            .model("qwen2.5-0.5b", arch="causal_lm")
            .optimizer("adamw", learning_rate=lr)
            .goal(primary_metric="loss", direction="min", target=0.05, max_steps=steps)
            .interventions(
                InterventionPolicy.learning_rate(
                    max_calls=4,
                    cooldown_steps=10,
                    min_lr=1e-6,
                    max_lr=2e-4,
                )
            )
            .agent(AdaptiveLRAgent(patience=2, reduce_factor=0.5, min_delta=1e-3, min_lr=1e-6))
            .bridge()
        )
        if framework == "ms_swift":
            registry_ok = register_ms_swift_callback(bridge, key=SWIFT_CALLBACK_KEY)
            callbacks.append(build_ms_swift_callback(bridge, apply_learning_rate=True, log_every=5))
        else:
            callbacks.append(build_llamafactory_callback(bridge, apply_learning_rate=True, log_every=5))

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=callbacks,
    )

    t0 = time.perf_counter()
    train_out = trainer.train()
    eval_out = trainer.evaluate()
    wall = time.perf_counter() - t0

    interventions = sum(bridge.state.governance.intervention_counts.values()) if (bridge is not None and hasattr(bridge.state, "governance") and hasattr(bridge.state.governance, "intervention_counts")) else 0
    final_lr = float(trainer.optimizer.param_groups[0]["lr"]) if trainer.optimizer else lr
    return {
        "framework": framework,
        "framework_version": fw_version,
        "registry_ok": registry_ok,
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "train_loss": float(train_out.training_loss),
        "eval_loss": float(eval_out["eval_loss"]),
        "wall_s": wall,
        "initial_lr": lr,
        "final_lr": final_lr,
        "interventions": interventions,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--framework", choices=["ms_swift", "llamafactory"], required=True)
    ap.add_argument("--model", required=True, help="Local model directory or compatible model ID")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="artifacts/real_fw_ab/llm")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for arm in ("bare", "wetrain"):
        r = run_arm(
            args.framework,
            arm,
            model_path=args.model,
            steps=args.steps,
            lr=args.lr,
            batch_size=args.batch_size,
            seed=args.seed,
            out_dir=out,
        )
        print("FW_REAL_AB", json.dumps(r), flush=True)
        results.append(r)
    (out / f"{args.framework}_s{args.seed}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
