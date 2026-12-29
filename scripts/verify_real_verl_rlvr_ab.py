#!/usr/bin/env python3
"""Real veRL 0.8.0 RLVR A/B comparison: Bare GRPO vs. WeTrain control plane.

Uses unmodified ``verl 0.8.0`` algorithmic primitives:
  - ``verl.trainer.ppo.core_algos.compute_grpo_outcome_advantage``
  - ``verl.trainer.ppo.core_algos.compute_policy_loss_vanilla``
  - ``verl.trainer.ppo.core_algos.kl_penalty``

Attached via WeTrain's public control-plane APIs:
  - ``build_verl_adapter`` (``VeRLControlAdapter``)
  - ``RLVRCurriculumController`` (online Beta-Binomial prompt routing + dynamic G_i)
  - ``PreCommitGate`` (NaN / Inf / divergence veto with optimizer-step rollback)

Model: local Qwen2.5-0.5B-Instruct (BF16 on CUDA)
Task : GSM8K verifiable exact-match reward (``#### <number>`` or ``\\boxed{}``)

Arms (compute-matched at ``rollouts_per_step`` total rollouts/step):
  - ``bare``            : uniform cyclic sampling, fixed G=6 (no curriculum)
  - ``wetrain_fixed_g`` : Beta-Binomial golden-zone prompt routing, fixed G=6
  - ``wetrain_curr``    : Beta-Binomial routing + dynamic G_i in {min_g, max_g}
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from _verl_gsm8k_utils import (
    DummyActorConfig,
    compute_token_logprobs,
    evaluate_gsm8k,
    extract_answer,
    format_prompt,
    gold_answer,
    pack_curriculum_batch,
    same_number,
    set_seed,
)
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from verl.trainer.ppo import core_algos

from wetrain.core.bridge import GenericTrainingBridge
from wetrain.core.experiment import Experiment
from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations.verl import build_verl_adapter
from wetrain.orchestration.rlvr_curriculum import RLVRCurriculumController


def run_arm(
    *,
    arm: str,
    seed: int,
    args: argparse.Namespace,
    tokenizer: Any,
    pool_items: list[tuple[str, str, str]],  # (pid, prompt_text, gold)
    eval_items: list[tuple[str, str]],
    ref_model: AutoModelForCausalLM,
    base_metrics: dict[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    set_seed(seed)
    device = torch.device("cuda:0")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = True
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)

    # WeTrain control-plane setup (real VeRLControlAdapter + PreCommitGate + Curriculum).
    fault_suffix = f"_{args.fault}" if args.fault != "none" else ""
    run_id = f"verl_{arm}_s{seed}{fault_suffix}"
    exp = Experiment(name=run_id).optimizer("adamw", learning_rate=args.lr)
    bridge: GenericTrainingBridge = exp.bridge()
    gate = PreCommitGate(
        PreCommitGatePolicy(
            max_loss_ratio=args.max_loss_ratio,
            max_kl=args.max_kl_veto,
            kl_metric="kl",
            reject_non_finite=True,
        )
    )
    adapter = build_verl_adapter(
        bridge,
        optimizer=optimizer,
        learning_rate=args.lr,
        pre_commit_gate=gate,
    )
    curriculum = (
        RLVRCurriculumController(
            min_group_size=args.min_g,
            max_group_size=args.max_g,
            exploration_bonus=args.exploration_bonus,
            golden_low=0.2,
            golden_high=0.8,
            decay=0.95,
        )
        if arm != "bare"
        else None
    )

    pool_map = {pid: (prompt, gold) for pid, prompt, gold in pool_items}
    pool_ids = [pid for pid, _, _ in pool_items]
    actor_cfg = DummyActorConfig(clip_ratio=args.clip_ratio, kl_loss_coef=args.kl_coef)

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    cursor = 0
    step_logs: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    total_groups = 0
    eff_groups = 0
    all0_groups = 0
    all1_groups = 0
    total_rollouts = 0
    eff_rollouts = 0
    all0_rollouts = 0
    all1_rollouts = 0
    total_gen_tokens = 0
    total_trunc = 0
    n_vetoes = 0
    kl_history: list[float] = []

    fault_steps = {int(s) for s in args.fault_steps.split(",") if s.strip()} if args.fault != "none" else set()

    for step in range(1, args.steps + 1):
        t_step = time.perf_counter()
        if arm == "bare":
            n_prompts = args.rollouts_per_step // args.bare_g
            chosen: list[tuple[str, int]] = []
            for _ in range(n_prompts):
                pid = pool_ids[cursor % len(pool_ids)]
                cursor += 1
                chosen.append((pid, args.bare_g))
        elif arm == "wetrain_fixed_g":
            chosen = pack_curriculum_batch(
                curriculum, pool_ids, budget=args.rollouts_per_step, fixed_g=args.bare_g
            )
        elif arm == "wetrain_curr":
            chosen = pack_curriculum_batch(
                curriculum, pool_ids, budget=args.rollouts_per_step, fixed_g=None
            )
        else:
            raise ValueError(f"Unknown arm: {arm}")

        # Expand prompts according to assigned group sizes G_i.
        expanded_prompts: list[str] = []
        expanded_golds: list[str] = []
        expanded_pids: list[str] = []
        group_indices: list[str] = []
        for g_idx, (pid, g_size) in enumerate(chosen):
            pr, go = pool_map[pid]
            for _ in range(g_size):
                expanded_prompts.append(pr)
                expanded_golds.append(go)
                expanded_pids.append(pid)
                group_indices.append(str(g_idx))

        # Rollout generation (BF16 batched).
        model.eval()
        enc = tokenizer(
            expanded_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        prompt_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            seq_ids = model.generate(
                **enc,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
                use_cache=True,
            )

        # Build attention mask where tokens after first EOS in response are masked out.
        seq_attn = torch.ones_like(seq_ids, dtype=torch.long)
        seq_attn[:, :prompt_len] = enc["attention_mask"]
        rewards_list: list[float] = []
        group_rewards: dict[str, list[tuple[str, float]]] = {}
        step_tokens = 0
        step_trunc = 0
        resp_ids_cpu = seq_ids[:, prompt_len:].cpu().tolist()
        for r_idx, row in enumerate(resp_ids_cpu):
            length = len(row)
            hit_eos = False
            for k, tok in enumerate(row):
                if tok == eos_id:
                    length = k + 1
                    hit_eos = True
                    break
            if length < seq_ids.shape[1] - prompt_len:
                seq_attn[r_idx, prompt_len + length :] = 0
            if not hit_eos and length >= args.max_new_tokens:
                step_trunc += 1
            step_tokens += length
            text = tokenizer.decode(row[:length], skip_special_tokens=True)
            rew = 1.0 if same_number(extract_answer(text), expanded_golds[r_idx]) else 0.0
            rewards_list.append(rew)
            group_rewards.setdefault(group_indices[r_idx], []).append((expanded_pids[r_idx], rew))

        # Group-level diagnostics & curriculum update.
        step_eff_g = 0
        step_all0_g = 0
        step_all1_g = 0
        step_eff_r = 0
        step_all0_r = 0
        step_all1_r = 0
        for _, items in group_rewards.items():
            pid = items[0][0]
            g_sz = len(items)
            n_ok = int(sum(r for _, r in items))
            if curriculum is not None:
                curriculum.update(pid, correct_count=n_ok, total_count=g_sz)
            total_groups += 1
            total_rollouts += g_sz
            if n_ok == 0:
                step_all0_g += 1
                all0_groups += 1
                step_all0_r += g_sz
                all0_rollouts += g_sz
            elif n_ok == g_sz:
                step_all1_g += 1
                all1_groups += 1
                step_all1_r += g_sz
                all1_rollouts += g_sz
            else:
                step_eff_g += 1
                eff_groups += 1
                step_eff_r += g_sz
                eff_rollouts += g_sz

        total_gen_tokens += step_tokens
        total_trunc += step_trunc

        # Build token-level outcome rewards for REAL verl compute_grpo_outcome_advantage.
        resp_len = seq_ids.shape[1] - prompt_len
        response_mask = seq_attn[:, prompt_len:].to(torch.float32)
        token_level_rewards = torch.zeros((len(rewards_list), resp_len), dtype=torch.float32, device=device)
        for r_idx, rew in enumerate(rewards_list):
            if rew != 0.0:
                last_pos = int(response_mask[r_idx].sum().item()) - 1
                if last_pos >= 0:
                    token_level_rewards[r_idx, last_pos] = rew

        advantages, _ = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=token_level_rewards,
            response_mask=response_mask,
            index=np.array(group_indices, dtype=object),
            norm_adv_by_std_in_grpo=(not args.no_std_norm),
        )

        # Compute reference logprobs (no grad).
        ref_logp, _ = compute_token_logprobs(
            ref_model, seq_ids, seq_attn, prompt_len, micro_batch_size=args.train_micro_bs, requires_grad=False
        )

        # On-policy update using REAL verl compute_policy_loss_vanilla + kl_penalty.
        model.train()
        optimizer.zero_grad(set_to_none=True)
        n_total = seq_ids.shape[0]
        # Snapshot old_log_prob once (needed if mini_epochs > 1; exact on-policy for 1 epoch).
        old_logp, _ = compute_token_logprobs(
            model, seq_ids, seq_attn, prompt_len, micro_batch_size=args.train_micro_bs, requires_grad=False
        )

        loss_val = 0.0
        kl_val = 0.0
        pg_loss_val = 0.0
        n_mb = math.ceil(n_total / args.train_micro_bs)
        for i in range(0, n_total, args.train_micro_bs):
            mb_ids = seq_ids[i : i + args.train_micro_bs]
            mb_attn = seq_attn[i : i + args.train_micro_bs]
            mb_old = old_logp[i : i + args.train_micro_bs]
            mb_ref = ref_logp[i : i + args.train_micro_bs]
            mb_adv = advantages[i : i + args.train_micro_bs]

            mb_logp, mb_mask = compute_token_logprobs(
                model, mb_ids, mb_attn, prompt_len, micro_batch_size=args.train_micro_bs, requires_grad=True
            )
            mb_pg_loss, _ = core_algos.compute_policy_loss_vanilla(
                old_log_prob=mb_old,
                log_prob=mb_logp,
                advantages=mb_adv,
                response_mask=mb_mask,
                loss_agg_mode="token-mean",
                config=actor_cfg,
            )
            mb_kl_tok = core_algos.kl_penalty(mb_logp, mb_ref, kl_penalty="low_var_kl")
            mask_sum = mb_mask.sum().clamp_min(1.0)
            mb_kl = (mb_kl_tok * mb_mask).sum() / mask_sum
            mb_loss = (mb_pg_loss + args.kl_coef * mb_kl) / n_mb
            mb_loss.backward()

            pg_loss_val += float(mb_pg_loss.detach().item()) / n_mb
            kl_val += float(mb_kl.detach().item()) / n_mb
            loss_val += float(mb_loss.detach().item())

        # Optional single-step NaN fault injection before optimizer.step().
        if args.fault == "nan" and step in fault_steps:
            for p in model.parameters():
                if p.grad is not None and p.grad.numel() > 0:
                    p.grad.view(-1)[0] = float("nan")
                    break

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())

        raw_metrics = {
            "actor/pg_loss": pg_loss_val,
            "actor/kl_loss": kl_val,
            "critic/rewards/mean": float(np.mean(rewards_list)),
            "response_length/mean": step_tokens / max(len(rewards_list), 1),
            "actor/grad_norm": grad_norm,
        }

        vetoed = False
        veto_reason = ""
        if arm != "bare":
            pre_res = adapter.evaluate_pre_commit(raw_metrics, step=step)
            if not pre_res.commit:
                vetoed = True
                veto_reason = str(pre_res.reason)
                n_vetoes += 1
                optimizer.zero_grad(set_to_none=True)

        if not vetoed:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # Report to WeTrain bridge (even for bare we skip bridge control; for wetrain we report).
        if arm != "bare":
            adapter.report_verl_step(raw_metrics, step=step)

        if math.isfinite(kl_val):
            kl_history.append(kl_val)

        dt = time.perf_counter() - t_step
        row_log = {
            "step": step,
            "reward_mean": round(float(np.mean(rewards_list)), 4),
            "pg_loss": round(pg_loss_val, 5),
            "kl": round(kl_val, 6),
            "grad_norm": round(grad_norm, 4) if math.isfinite(grad_norm) else "nan",
            "eff_rollout_ratio": round(step_eff_r / max(len(rewards_list), 1), 4),
            "all0_rollout_ratio": round(step_all0_r / max(len(rewards_list), 1), 4),
            "all1_rollout_ratio": round(step_all1_r / max(len(rewards_list), 1), 4),
            "mean_tokens": round(step_tokens / max(len(rewards_list), 1), 1),
            "trunc_rate": round(step_trunc / max(len(rewards_list), 1), 4),
            "vetoed": vetoed,
            "veto_reason": veto_reason,
            "step_s": round(dt, 2),
        }
        step_logs.append(row_log)
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"[{run_id}] step {step:02d}/{args.steps} "
                f"rew={row_log['reward_mean']:.3f} eff={row_log['eff_rollout_ratio']:.2f} "
                f"(0:{row_log['all0_rollout_ratio']:.2f} 1:{row_log['all1_rollout_ratio']:.2f}) "
                f"kl={row_log['kl']:.5f} tok={row_log['mean_tokens']:.0f} "
                f"veto={vetoed} t={dt:.1f}s",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t_start
    final_metrics = evaluate_gsm8k(model, tokenizer, eval_items, max_new_tokens=args.eval_max_tokens, batch_size=32)

    summary = {
        "arm": arm,
        "seed": seed,
        "verl_version": __import__("verl").__version__,
        "model_path": args.model_path,
        "steps": args.steps,
        "pool_size": args.pool_size,
        "rollouts_per_step": args.rollouts_per_step,
        "fault": args.fault,
        "base_acc": base_metrics["accuracy"],
        "final_acc": final_metrics["accuracy"],
        "delta_pp": (final_metrics["accuracy"] - base_metrics["accuracy"]) * 100.0,
        "base_mean_tokens": base_metrics["mean_tokens"],
        "final_mean_tokens": final_metrics["mean_tokens"],
        "base_trunc_rate": base_metrics["truncation_rate"],
        "final_trunc_rate": final_metrics["truncation_rate"],
        "effective_rollout_ratio": eff_rollouts / max(total_rollouts, 1),
        "all0_rollout_ratio": all0_rollouts / max(total_rollouts, 1),
        "all1_rollout_ratio": all1_rollouts / max(total_rollouts, 1),
        "effective_group_ratio": eff_groups / max(total_groups, 1),
        "mean_train_reward_last4": float(np.mean([r["reward_mean"] for r in step_logs[-4:]])),
        "mean_gen_tokens": total_gen_tokens / max(total_rollouts, 1),
        "train_trunc_rate": total_trunc / max(total_rollouts, 1),
        "mean_kl": float(np.mean(kl_history)) if kl_history else float("nan"),
        "n_vetoes": n_vetoes,
        "train_wall_s": train_wall_s,
        "steps_log": step_logs,
    }

    res_path = out_dir / f"{run_id}.json"
    res_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"==> DONE {run_id}: base={base_metrics['accuracy']*100:.2f}% "
        f"final={final_metrics['accuracy']*100:.2f}% (delta={summary['delta_pp']:+.2f} pp) "
        f"eff_r={summary['effective_rollout_ratio']*100:.1f}% "
        f"(all0={summary['all0_rollout_ratio']*100:.1f}%, all1={summary['all1_rollout_ratio']*100:.1f}%) "
        f"tok={final_metrics['mean_tokens']:.1f} trunc={final_metrics['truncation_rate']*100:.1f}% "
        f"veto={n_vetoes} wall={train_wall_s:.1f}s",
        flush=True,
    )

    del model, optimizer, ref_logp, advantages, old_logp
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True, help="Local model directory or compatible model ID")
    parser.add_argument("--out-dir", default="artifacts/scale_agent/results/verl_rlvr_ab")
    parser.add_argument("--arms", default="bare,wetrain_fixed_g,wetrain_curr")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--pool-size", type=int, default=48)
    parser.add_argument("--eval-size", type=int, default=200)
    parser.add_argument("--rollouts-per-step", type=int, default=48)
    parser.add_argument("--bare-g", type=int, default=6)
    parser.add_argument("--min-g", type=int, default=4)
    parser.add_argument("--max-g", type=int, default=8)
    parser.add_argument("--exploration-bonus", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--max-kl-veto", type=float, default=0.10)
    parser.add_argument("--max-loss-ratio", type=float, default=None)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--eval-max-tokens", type=int, default=384)
    parser.add_argument("--train-micro-bs", type=int, default=4)
    parser.add_argument("--no-std-norm", action="store_true")
    parser.add_argument("--fault", choices=["none", "nan"], default="none")
    parser.add_argument("--fault-steps", default="8")
    parser.add_argument("--log-every", type=int, default=4)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_ds = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=1234).select(range(args.pool_size))
    test_ds = load_dataset("openai/gsm8k", "main", split="test").select(range(args.eval_size))

    pool_items = [
        (f"gsm_{i}", format_prompt(tokenizer, ex["question"]), gold_answer(ex["answer"]))
        for i, ex in enumerate(train_ds)
    ]
    eval_items = [
        (format_prompt(tokenizer, ex["question"]), gold_answer(ex["answer"]))
        for ex in test_ds
    ]

    device = torch.device("cuda:0")
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    print(f"Loaded ref model & datasets (pool={len(pool_items)}, eval={len(eval_items)}). Running base eval...", flush=True)
    base_metrics = evaluate_gsm8k(ref_model, tokenizer, eval_items, max_new_tokens=args.eval_max_tokens, batch_size=32)
    print(
        f"BASE GSM8K (n={base_metrics['total']}): acc={base_metrics['accuracy']*100:.2f}% "
        f"tok={base_metrics['mean_tokens']:.1f} trunc={base_metrics['truncation_rate']*100:.1f}%",
        flush=True,
    )
    (out_dir / "base_eval.json").write_text(json.dumps(base_metrics, indent=2), encoding="utf-8")

    all_summaries: list[dict[str, Any]] = []
    for seed in seeds:
        for arm in arms:
            all_summaries.append(
                run_arm(
                    arm=arm,
                    seed=seed,
                    args=args,
                    tokenizer=tokenizer,
                    pool_items=pool_items,
                    eval_items=eval_items,
                    ref_model=ref_model,
                    base_metrics=base_metrics,
                    out_dir=out_dir,
                )
            )

    # Print aggregate table.
    print("\n=== AGGREGATE SUMMARY ===")
    for arm in arms:
        rows = [s for s in all_summaries if s["arm"] == arm]
        accs = [r["final_acc"] * 100.0 for r in rows]
        effs = [r["effective_rollout_ratio"] * 100.0 for r in rows]
        all0s = [r["all0_rollout_ratio"] * 100.0 for r in rows]
        all1s = [r["all1_rollout_ratio"] * 100.0 for r in rows]
        toks = [r["final_mean_tokens"] for r in rows]
        trcs = [r["final_trunc_rate"] * 100.0 for r in rows]
        walls = [r["train_wall_s"] for r in rows]
        sd = float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0
        print(
            f"{arm:16s} | acc={np.mean(accs):5.2f}±{sd:4.2f}% | "
            f"eff_r={np.mean(effs):4.1f}% (0:{np.mean(all0s):4.1f} 1:{np.mean(all1s):4.1f}) | "
            f"tok={np.mean(toks):5.1f} | trunc={np.mean(trcs):4.1f}% | wall={np.mean(walls):5.1f}s"
        )


if __name__ == "__main__":
    main()
