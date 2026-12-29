"""TRL SFTTrainer + WeTrain control-plane verification (offline, no Hub).

Architecture (Bridge, not a Trainer fork):
- TRL ``SFTTrainer`` owns the SFT loop / native checkpoints
- WeTrain observes via TrainerCallback and may safely sync LR
- Uses a tiny randomly-initialized GPT-2 + local WordLevel tokenizer

A/B verify (offline random tiny GPT-2)::

    PYTHONPATH=src python examples/trl_sft_wetrain_demo.py --ab --max-steps 12

实测 (Hub tiny model on MPS)::

    PYTHONPATH=src python examples/trl_sft_wetrain_demo.py --ab --hub-model sshleifer/tiny-gpt2 \\
        --device mps --max-steps 20 --root artifacts/trl_sft_real_mps
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

from wetrain import Experiment, InterventionPolicy, MemoryAgent, ReportAgent, StageMachineAgent
from wetrain.integrations import HoldLRScheduler, build_hf_trainer_callback


def _require_trl():
    try:
        from datasets import Dataset  # type: ignore[import-not-found]
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
        from tokenizers.models import WordLevel  # type: ignore[import-not-found]
        from tokenizers.pre_tokenizers import Whitespace  # type: ignore[import-not-found]
        from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast  # type: ignore[import-not-found]
        from trl import SFTConfig, SFTTrainer  # type: ignore[import-not-found]
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(
            "trl (+ transformers, datasets, tokenizers) required. "
            "Install with: pip install 'trl>=0.20' transformers datasets tokenizers"
        ) from exc
    return Dataset, Tokenizer, WordLevel, Whitespace, GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, SFTConfig, SFTTrainer


def _build_tokenizer(vocab_size: int = 128):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {f"t{i}": i for i in range(vocab_size - 2)}
    vocab["[PAD]"] = vocab_size - 2
    vocab["[UNK]"] = vocab_size - 1
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[PAD]",
        bos_token="[PAD]",
    )


def _build_dataset(n: int = 48, seq_tokens: int = 8, *, natural: bool = False):
    from datasets import Dataset

    if natural:
        base = [
            "WeTrain observes foreign trainers and may safely sync learning rate.",
            "TRL SFTTrainer owns the step loop while WeTrain stays a control plane.",
            "HoldLRScheduler prevents default schedulers from overwriting mutations.",
            "Bridge mode prefers observe, govern, remember, and rollback.",
        ]
        texts = [base[i % len(base)] + f" sample-{i}" for i in range(n)]
    else:
        texts = [" ".join(f"t{(i + j) % 50}" for j in range(seq_tokens)) for i in range(n)]
    return Dataset.from_dict({"text": texts})


def run_arm(
    *,
    name: str,
    root: Path,
    max_steps: int,
    lr: float,
    govern: bool,
    seed: int = 0,
    hub_model: str | None = None,
    device: str = "cpu",
    batch_size: int = 2,
) -> dict[str, Any]:
    _require_trl()
    from transformers import AutoModelForCausalLM, AutoTokenizer, GPT2Config, GPT2LMHeadModel
    from trl import SFTConfig, SFTTrainer

    torch.manual_seed(seed)

    arm_root = root / name
    arm_root.mkdir(parents=True, exist_ok=True)
    if hub_model:
        tokenizer = AutoTokenizer.from_pretrained(hub_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(hub_model)
        dataset = _build_dataset(n=64, natural=True)
        model_id = hub_model
    else:
        vocab_size = 128
        config = GPT2Config(
            n_layer=2,
            n_head=2,
            n_embd=64,
            n_positions=64,
            vocab_size=vocab_size,
            bos_token_id=vocab_size - 2,
            eos_token_id=vocab_size - 2,
            pad_token_id=vocab_size - 2,
        )
        model = GPT2LMHeadModel(config)
        tokenizer = _build_tokenizer(vocab_size)
        dataset = _build_dataset()
        model_id = "local-random-gpt2"

    if device == "mps" and hasattr(model, "to"):
        model = model.to("mps")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    builder = (
        Experiment(name)
        .artifacts(arm_root)
        .optimizer("adamw", learning_rate=lr)
        .goal(primary_metric="loss", direction="min", target=1e-9, max_steps=max_steps)
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    if govern:
        builder = builder.interventions(
            InterventionPolicy.learning_rate(
                max_calls=max(max_steps * 2, 12),
                cooldown_steps=1,
                min_lr=1e-7,
                max_lr=max(lr * 10.0, 1e-2),
            )
        ).agent(
            StageMachineAgent(
                warmup_steps=max(max_steps * 2, 8),
                plateau_patience=2,
                recover_patience=2,
                aggressive_factor=0.5,
                cooldown_steps=1,
                target_lr=lr,
                start_lr=max(lr * 0.2, 1e-6),
                min_delta=1e-4,
            )
        )

    # framework tag stays huggingface for TRL native; Unsloth uses build_unsloth_callback.
    callback = build_hf_trainer_callback(builder.bridge(), optimizer=optimizer, log_every=1)
    scheduler = HoldLRScheduler(optimizer)
    use_cpu = device == "cpu"
    args = SFTConfig(
        output_dir=str(arm_root / "trl-out"),
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        logging_steps=1,
        learning_rate=lr,
        lr_scheduler_type="constant",
        report_to=[],
        save_strategy="no",
        use_cpu=use_cpu,
        seed=seed,
        data_seed=seed,
        disable_tqdm=True,
        max_length=64 if hub_model else 32,
        dataset_text_field="text",
        packing=False,
        bf16=False,
        fp16=False,
    )
    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[callback],
        optimizers=(optimizer, scheduler),
    )
    train_result = trainer.train()
    bridge = callback.adapter.bridge
    final_lr = float(optimizer.param_groups[0]["lr"])
    loss_hist: list[float] = []
    lr_hist: list[float] = []
    for row in getattr(trainer.state, "log_history", None) or []:
        if not isinstance(row, dict):
            continue
        if isinstance(row.get("loss"), (int, float)):
            loss_hist.append(float(row["loss"]))
        if isinstance(row.get("learning_rate"), (int, float)):
            lr_hist.append(float(row["learning_rate"]))
    lr_changed = abs(final_lr - lr) > 1e-12 or (
        bool(lr_hist) and any(abs(value - lr) > 1e-12 for value in lr_hist)
    )
    return {
        "name": name,
        "govern": govern,
        "model": model_id,
        "device": device,
        "framework": getattr(callback, "framework", "huggingface"),
        "train_loss": float(train_result.training_loss),
        "final_lr": final_lr,
        "initial_lr": lr,
        "lr_changed": lr_changed,
        "lr_history": lr_hist,
        "loss_history": loss_hist,
        "optimizer_bound": callback.adapter.optimizer is optimizer,
        "wetrain_status": bridge.state.status,
        "wetrain_steps": int(bridge.state.step),
        "metrics": dict(bridge.state.metrics),
        "timeline_tail": list(bridge.event_log.timeline()[-12:]),
        "hold_scheduler": True,
    }


def write_plots(summary: dict[str, Any], root: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir = root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    arms = summary.get("arms") or {}

    fig, ax = plt.subplots(figsize=(8, 4.5))
    drew = 0
    for key, arm in arms.items():
        hist = arm.get("loss_history") or []
        if not hist:
            continue
        ax.plot(range(1, len(hist) + 1), hist, marker="o", label=key)
        drew += 1
    if drew:
        ax.set_xlabel("log step")
        ax.set_ylabel("train loss")
        ax.set_title("TRL SFTTrainer + WeTrain: loss curves")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        path = plots_dir / "loss_curves.png"
        fig.savefig(path, dpi=140)
        written.append(path)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    labels = list(arms)
    initials = [float(arms[k]["initial_lr"]) for k in labels]
    finals = [float(arms[k]["final_lr"]) for k in labels]
    x = range(len(labels))
    width = 0.35
    ax.bar([i - width / 2 for i in x], initials, width, label="initial lr", color="#457b9d")
    ax.bar([i + width / 2 for i in x], finals, width, label="final lr", color="#2a9d8f")
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("learning rate")
    ax.set_title("TRL SFT LR: observe-only vs WeTrain govern")
    ax.legend()
    ax.set_yscale("log")
    fig.tight_layout()
    path = plots_dir / "lr_compare.png"
    fig.savefig(path, dpi=140)
    written.append(path)
    plt.close(fig)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/trl_sft_verify"))
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--ab", action="store_true", help="Run observe-only vs StageMachine A/B")
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--hub-model",
        default=None,
        help="Optional Hub model id for real smoke (e.g. sshleifer/tiny-gpt2); default=local random GPT-2",
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"], help="Train device")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch.cuda.is_available() is False")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps requested but MPS is unavailable")

    common = dict(
        root=args.root,
        max_steps=args.max_steps,
        lr=args.lr,
        hub_model=args.hub_model,
        device=args.device,
        batch_size=args.batch_size,
    )

    if args.ab:
        baseline = run_arm(name="baseline_observe", govern=False, seed=0, **common)
        governed = run_arm(name="wetrain_govern", govern=True, seed=0, **common)
        checks = {
            "both_observed": baseline["wetrain_steps"] >= 1 and governed["wetrain_steps"] >= 1,
            "optimizer_bound": baseline["optimizer_bound"] and governed["optimizer_bound"],
            "baseline_lr_stable": not baseline["lr_changed"],
            "wetrain_intervened": governed["lr_changed"],
            "framework_tag_huggingface": baseline["framework"] == "huggingface"
            and governed["framework"] == "huggingface",
        }
        mode = "trl_sft_hub" if args.hub_model else "trl_sft_offline"
        summary = {
            "mode": mode,
            "architecture": "bridge",
            "ab": True,
            "hub_model": args.hub_model,
            "device": args.device,
            "max_steps": args.max_steps,
            "arms": {"baseline_observe": baseline, "wetrain_govern": governed},
            "checks": checks,
            "effective": all(checks.values()),
            "claim": (
                "WeTrain TRL SFT support is effective when SFTTrainer callbacks observe steps, "
                "bind the optimizer, keep baseline LR stable, and StageMachine changes LR under "
                "InterventionPolicy with HoldLRScheduler. Does not claim SFT quality gains."
            ),
        }
    else:
        arm = run_arm(name="wetrain_govern", govern=True, seed=0, **common)
        mode = "trl_sft_hub" if args.hub_model else "trl_sft_offline"
        summary = {
            "mode": mode,
            "architecture": "bridge",
            "ab": False,
            "hub_model": args.hub_model,
            "device": args.device,
            "max_steps": args.max_steps,
            "arms": {"wetrain_govern": arm},
            "effective": arm["wetrain_steps"] >= 1 and arm["optimizer_bound"] and arm["lr_changed"],
            "claim": "Single governed TRL SFTTrainer run observed by WeTrain callback.",
        }

    plot_paths: list[str] = []
    if args.plot:
        try:
            plot_paths = [str(p) for p in write_plots(summary, args.root)]
            summary["plots"] = plot_paths
        except Exception as exc:  # pragma: no cover
            print(f"plot_error={exc}")

    out = args.root / "trl_sft_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(f"mode={summary['mode']} ab={summary.get('ab')} effective={summary.get('effective')}")
    print(f"hub_model={args.hub_model} device={args.device}")
    print(f"summary={out}")
    if plot_paths:
        print(f"plots={plot_paths}")
    if summary.get("ab"):
        print(f"checks={summary['checks']}")
        for name, arm in summary["arms"].items():
            print(
                f"  {name}: steps={arm['wetrain_steps']} "
                f"train_loss={arm['train_loss']:.6f} "
                f"lr={arm['initial_lr']:.6g}->{arm['final_lr']:.6g} "
                f"status={arm['wetrain_status']}"
            )
    else:
        arm = next(iter(summary["arms"].values()))
        print(f"train_loss={arm['train_loss']:.6f} final_lr={arm['final_lr']:.8f} steps={arm['wetrain_steps']}")
    return 0 if summary.get("effective") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
