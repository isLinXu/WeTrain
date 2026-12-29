#!/usr/bin/env python3
"""Real multi-GPU TRL GRPO verification of WeTrain's synchronized pre-commit barrier.

Launch with ``torchrun --nproc_per_node=N`` (NCCL). The host engine is unmodified
HuggingFace TRL ``GRPOTrainer`` running DDP or FSDP2 (``FULL_SHARD``); WeTrain is
attached purely through a ``TrainerCallback.on_pre_optimizer_step`` hook composed
from public governance APIs:

* every rank computes local risk metrics over the gradients it owns (post-clip),
* ``DistributedPreCommitBarrier`` gathers them over NCCL, Rank-0 evaluates a
  ``PreCommitGate``, and broadcasts one decision,
* on veto every rank drops its gradients so ``optimizer.step()`` is skipped
  consistently (no weight or AdamW-moment update on any rank).

Arms
----
``bare``         no control-plane veto.
``wetrain``      synchronized Rank-0 barrier veto (the WeTrain design).
``independent``  each rank vetoes on its own local metrics (no consensus).

Faults are injected on a single rank after gradient all-reduce / clipping and
before ``optimizer.step()`` (models silent single-device corruption):
``noise`` adds unit-variance Gaussian noise to every local gradient element;
``nan`` writes one NaN into one local gradient tensor.

Run ``--eval-only`` afterwards to score a saved model on GSM8K test (greedy).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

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


def build_prompt(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


# --------------------------------------------------------------------------- train


def _local(t: Any) -> Any:
    """Return the rank-local tensor of a (possibly DTensor) gradient."""
    return t._local_tensor if hasattr(t, "_local_tensor") else t


def run_train(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist
    from datasets import load_dataset
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from wetrain.governance.distributed_pre_commit import (
        DistributedPreCommitBarrier,
        TorchDistributedBackend,
    )
    from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fault_steps = {int(s) for s in args.fault_steps.split(",") if s.strip()} if args.fault != "none" else set()

    ds = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=1234)
    ds = ds.map(lambda ex: {"prompt": build_prompt(ex["question"]), "gold": gold_answer(ex["answer"])})
    ds = ds.remove_columns([c for c in ds.column_names if c not in ("prompt", "gold")])

    def correctness_reward(completions: list[Any], gold: list[str], **_: Any) -> list[float]:
        rewards = []
        for comp, g in zip(completions, gold, strict=True):
            text = comp[0]["content"] if isinstance(comp, list) else str(comp)
            rewards.append(1.0 if same_number(extract_answer(text), g) else 0.0)
        return rewards

    policy = PreCommitGatePolicy(max_grad_norm=args.gate_max_grad_norm, grad_norm_metric="grad_norm")

    class ControlState:
        barrier: DistributedPreCommitBarrier | None = None
        local_gate: PreCommitGate | None = None
        records: list[dict[str, Any]] = []
        logs: list[dict[str, Any]] = []

    st = ControlState()

    class FaultInjector(TrainerCallback):
        def on_pre_optimizer_step(self, a, state, control, model=None, **kw):  # noqa: ANN001
            step = state.global_step + 1
            if step not in fault_steps or dist.get_rank() != args.fault_rank:
                return
            with torch.no_grad():
                first = True
                for p in model.parameters():
                    if p.grad is None:
                        continue
                    g = _local(p.grad)
                    if g.numel() == 0:
                        continue
                    if args.fault == "noise":
                        g.add_(torch.randn_like(g) * args.noise_scale)
                    elif args.fault == "nan" and first:
                        g.view(-1)[0] = float("nan")
                        first = False

    class PreCommitHook(TrainerCallback):
        def on_pre_optimizer_step(self, a, state, control, model=None, **kw):  # noqa: ANN001
            step = state.global_step + 1
            t0 = time.perf_counter()
            with torch.no_grad():
                sq = torch.zeros((), device=torch.cuda.current_device(), dtype=torch.float64)
                for p in model.parameters():
                    if p.grad is not None:
                        g = _local(p.grad)
                        if g.numel():
                            sq += g.detach().double().pow(2).sum()
                local_gn = float(sq.sqrt().item())
            t1 = time.perf_counter()
            metrics = {"grad_norm": local_gn}
            commit = True
            reason = "healthy"
            failing: list[int] = []
            if args.arm == "wetrain":
                dec = st.barrier.evaluate_synchronized(step=step, local_metrics=metrics)
                commit, reason, failing = dec.commit, dec.reason, list(dec.failing_ranks)
            elif args.arm == "independent":
                dec1 = st.local_gate.evaluate(step=step, metrics=metrics)
                commit, reason = dec1.commit, dec1.reason
            t2 = time.perf_counter()
            if not commit:
                for p in model.parameters():
                    p.grad = None
            st.records.append(
                {
                    "step": step,
                    "rank": dist.get_rank(),
                    "local_grad_norm": local_gn if math.isfinite(local_gn) else str(local_gn),
                    "commit": commit,
                    "reason": reason,
                    "failing_ranks": failing,
                    "metric_ms": (t1 - t0) * 1e3,
                    "barrier_ms": (t2 - t1) * 1e3,
                    "fault_injected": step in fault_steps and dist.get_rank() == args.fault_rank,
                }
            )

    class LogTap(TrainerCallback):
        def on_log(self, a, state, control, logs=None, **kw):  # noqa: ANN001
            if logs and dist.get_rank() == 0:
                st.logs.append({"step": state.global_step, **{k: v for k, v in logs.items() if isinstance(v, (int, float))}})

    cfg_kwargs: dict[str, Any] = dict(
        output_dir=str(out / "trainer"),
        per_device_train_batch_size=args.per_device_batch,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        beta=0.0,
        max_steps=args.steps,
        logging_steps=1,
        bf16=True,
        max_grad_norm=1.0,
        save_strategy="no",
        report_to=[],
        seed=args.seed,
        data_seed=args.seed,
        log_completions=False,
        gradient_checkpointing=args.grad_ckpt,
        ddp_find_unused_parameters=False,
    )
    if args.mode == "fsdp":
        cfg_kwargs["fsdp"] = "full_shard auto_wrap"
        cfg_kwargs["fsdp_config"] = {
            "fsdp_version": 2,
            "reshard_after_forward": True,
            "transformer_layer_cls_to_wrap": ["Qwen2DecoderLayer"],
            "state_dict_type": "FULL_STATE_DICT",
        }
    config = GRPOConfig(**cfg_kwargs)

    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=[correctness_reward],
        args=config,
        train_dataset=ds,
        callbacks=[FaultInjector(), PreCommitHook(), LogTap()],
    )
    # torch.distributed is initialized by the trainer's Accelerator by now.
    if args.arm == "wetrain":
        st.barrier = DistributedPreCommitBarrier(PreCommitGate(policy), backend=TorchDistributedBackend())
    elif args.arm == "independent":
        st.local_gate = PreCommitGate(policy)

    rank = dist.get_rank()
    world = dist.get_world_size()
    backend_name = dist.get_backend()
    t_start = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - t_start

    # ---- post-run integrity checks
    import torch.distributed as d

    nonfinite = 0
    max_div = 0.0
    with torch.no_grad():
        for p in trainer.model.parameters():
            loc = _local(p.data)
            nonfinite += int((~torch.isfinite(loc)).sum().item())
        if args.mode == "ddp":
            for p in trainer.model.parameters():
                ref = p.data.detach().clone()
                d.broadcast(ref, src=0)
                diff = (p.data.float() - ref.float()).abs()
                diff = torch.nan_to_num(diff, nan=float("inf"))
                max_div = max(max_div, float(diff.max().item()))
    nf_t = torch.tensor([nonfinite], device=torch.cuda.current_device(), dtype=torch.long)
    d.all_reduce(nf_t)
    div_t = torch.tensor([max_div], device=torch.cuda.current_device(), dtype=torch.float64)
    d.all_reduce(div_t, op=d.ReduceOp.MAX)

    all_records = [None] * world
    d.all_gather_object(all_records, st.records)
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    peaks = [None] * world
    d.all_gather_object(peaks, peak_gb)

    trainer.save_model(str(out / "model"))
    if rank == 0:
        trainer.processing_class.save_pretrained(str(out / "model"))
        recs = [r for rr in all_records for r in rr]
        r0 = [r for r in recs if r["rank"] == 0]
        vetoed_steps = sorted({r["step"] for r in recs if not r["commit"]})
        per_step_commit: dict[int, set[bool]] = {}
        for r in recs:
            per_step_commit.setdefault(r["step"], set()).add(r["commit"])
        split_steps = sorted(s for s, v in per_step_commit.items() if len(v) > 1)
        barrier = [r["barrier_ms"] for r in recs]
        summary = {
            "model": args.model,
            "mode": args.mode,
            "arm": args.arm,
            "fault": args.fault,
            "fault_steps": sorted(fault_steps),
            "fault_rank": args.fault_rank,
            "seed": args.seed,
            "steps": args.steps,
            "world_size": world,
            "backend": backend_name,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "wall_s": wall,
            "sec_per_step": wall / max(1, args.steps),
            "vetoed_steps": vetoed_steps,
            "split_decision_steps": split_steps,
            "nonfinite_params_total": int(nf_t.item()),
            "max_cross_rank_param_divergence": float(div_t.item()) if args.mode == "ddp" else None,
            "barrier_ms_mean": sum(barrier) / len(barrier) if barrier else None,
            "barrier_ms_max": max(barrier) if barrier else None,
            "metric_ms_mean": sum(r["metric_ms"] for r in recs) / len(recs) if recs else None,
            "peak_mem_gb_per_rank": peaks,
            "train_reward_curve": [(lg["step"], lg.get("reward")) for lg in st.logs if "reward" in lg],
            "rank0_grad_norms": [(r["step"], r["local_grad_norm"]) for r in r0],
        }
        (out / "train_summary.json").write_text(json.dumps(summary, indent=2))
        (out / "control_records.json").write_text(json.dumps(recs))
        (out / "train_logs.json").write_text(json.dumps(st.logs))
        print("TRAIN_SUMMARY", json.dumps({k: summary[k] for k in (
            "arm", "fault", "seed", "wall_s", "vetoed_steps", "split_decision_steps",
            "nonfinite_params_total", "max_cross_rank_param_divergence", "barrier_ms_mean")}), flush=True)
    d.barrier()


# --------------------------------------------------------------------------- eval


def run_eval(args: argparse.Namespace) -> None:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = args.eval_model
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    nonfinite = sum(int((~torch.isfinite(p)).sum().item()) for p in model.parameters())
    test = load_dataset("openai/gsm8k", "main", split="test").select(range(args.eval_n))
    prompts = [tok.apply_chat_template(build_prompt(q), tokenize=False, add_generation_prompt=True) for q in test["question"]]
    golds = [gold_answer(a) for a in test["answer"]]
    correct: list[int] = []
    t0 = time.perf_counter()
    for i in range(0, len(prompts), args.eval_batch):
        batch = tok(prompts[i : i + args.eval_batch], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            gen = model.generate(**batch, max_new_tokens=args.eval_max_new_tokens, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(gen[:, batch["input_ids"].shape[1]:], skip_special_tokens=True)
        for t, g in zip(texts, golds[i : i + args.eval_batch], strict=True):
            correct.append(int(same_number(extract_answer(t), g)))
    res = {
        "model_path": path,
        "eval_n": len(correct),
        "accuracy": sum(correct) / len(correct),
        "per_problem": correct,
        "nonfinite_params": nonfinite,
        "eval_s": time.perf_counter() - t0,
    }
    Path(args.eval_out).write_text(json.dumps(res))
    print("EVAL", json.dumps({k: res[k] for k in ("model_path", "accuracy", "nonfinite_params")}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--mode", choices=["ddp", "fsdp"], default="fsdp")
    ap.add_argument("--arm", choices=["bare", "wetrain", "independent"], default="wetrain")
    ap.add_argument("--fault", choices=["none", "noise", "nan"], default="none")
    ap.add_argument("--fault-steps", default="15,30,45")
    ap.add_argument("--fault-rank", type=int, default=1)
    ap.add_argument("--noise-scale", type=float, default=1.0)
    ap.add_argument("--gate-max-grad-norm", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=2e-6)
    ap.add_argument("--per-device-batch", type=int, default=32)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--max-completion-length", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--out-dir", default="results/trl_nccl/run")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--eval-model", default=None)
    ap.add_argument("--eval-out", default=None)
    ap.add_argument("--eval-n", type=int, default=500)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--eval-max-new-tokens", type=int, default=384)
    args = ap.parse_args()
    if args.eval_only:
        if not args.eval_model or not args.eval_out:
            sys.exit("--eval-only requires --eval-model and --eval-out")
        run_eval(args)
    else:
        if "RANK" not in os.environ:
            sys.exit("launch training with torchrun --nproc_per_node=N")
        run_train(args)


if __name__ == "__main__":
    main()
