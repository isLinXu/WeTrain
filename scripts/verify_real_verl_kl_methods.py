#!/usr/bin/env python3
"""Method & scale study on real veRL 0.8.0 RLVR: solving cumulative KL veto deadlock.

Compares four exact control-plane strategies on identical compute (36 rollouts/step):
  1. ``bare``                  : unmodified veRL GRPO (uniform cyclic, G=6, fixed lr & kl_coef).
  2. ``curr_hard_veto``        : RLVRCurriculum + naive skip-only PreCommitGate(max_kl=0.10).
                                 Demonstrates cumulative KL hard-veto deadlock.
  3. ``curr_adaptive_kl``      : RLVRCurriculum + PreCommitGate(reject_non_finite=True) +
                                 adaptive KL-coef / LR trust-region damping (zero deadlock).
  4. ``curr_anchor_rollback``  : RLVRCurriculum + PreCommitGate(reject_non_finite=True) +
                                 in-memory safe-anchor rollback when kl > hard_kl + damping.

Uses real ``verl 0.8.0`` primitives (``compute_grpo_outcome_advantage``,
``compute_policy_loss_vanilla``, ``kl_penalty("low_var_kl")``) and WeTrain's
``build_verl_adapter``, ``PreCommitGate``, and ``RLVRCurriculumController``.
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
    set_optimizer_lr,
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
from wetrain.orchestration.rlvr_trust_region import AdaptiveKLLRController, TrustRegionConfig


def clone_state_cpu(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


def restore_state_cpu(model: torch.nn.Module, snap: dict[str, torch.Tensor]) -> None:
    device = next(model.parameters()).device
    with torch.no_grad():
        for k, v in model.state_dict().items():
            v.copy_(snap[k].to(device))


def run_arm(
    *,
    arm: str,
    seed: int,
    args: argparse.Namespace,
    tokenizer: Any,
    pool_items: list[tuple[str, str, str]],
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
    cur_lr = args.lr
    cur_kl_coef = args.kl_coef
    optimizer = torch.optim.AdamW(model.parameters(), lr=cur_lr, weight_decay=0.0)

    run_id = f"verl_{args.tag}_{arm}_s{seed}"
    exp = Experiment(name=run_id).optimizer("adamw", learning_rate=cur_lr)
    bridge: GenericTrainingBridge = exp.bridge()
    gate = PreCommitGate(
        PreCommitGatePolicy(
            max_loss_ratio=None,
            max_kl=args.hard_kl if arm == "curr_hard_veto" else None,
            kl_metric="kl",
            reject_non_finite=True,
        )
    )
    adapter = build_verl_adapter(
        bridge,
        optimizer=optimizer,
        learning_rate=cur_lr,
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
    actor_cfg = DummyActorConfig(clip_ratio=args.clip_ratio, kl_loss_coef=cur_kl_coef)

    # Ping-pong safe anchor (CPU RAM) for rollback-capable arms.
    anchor_state: dict[str, torch.Tensor] | None = (
        clone_state_cpu(model) if arm in ("curr_anchor_rollback", "curr_rel_trust_region") else None
    )
    anchor_step = 0
    tr_ctrl = (
        AdaptiveKLLRController(
            TrustRegionConfig(
                base_lr=args.lr,
                base_kl_coef=args.kl_coef,
                max_kl_coef=args.max_kl_coef,
                warmup_steps=3,
                soft_kl_multiplier=2.0,
                hard_kl_multiplier=3.5,
                min_soft_kl=0.012,
                min_hard_kl=0.025,
                enable_length_guard=True,
                min_length_ratio=0.78,
            )
        )
        if arm == "curr_rel_trust_region"
        else None
    )

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    cursor = 0
    step_logs: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    total_rollouts = 0
    eff_rollouts = 0
    all0_rollouts = 0
    all1_rollouts = 0
    n_vetoes = 0
    n_rollbacks = 0
    n_damp_events = 0
    kl_history: list[float] = []

    for step in range(1, args.steps + 1):
        t_step = time.perf_counter()
        if arm == "bare":
            n_prompts = args.rollouts_per_step // args.bare_g
            chosen = [(pool_ids[(cursor + k) % len(pool_ids)], args.bare_g) for k in range(n_prompts)]
            cursor += n_prompts
        else:
            chosen = pack_curriculum_batch(
                curriculum, pool_ids, budget=args.rollouts_per_step, fixed_g=None
            )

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

        model.eval()
        enc = tokenizer(
            expanded_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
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

        seq_attn = torch.ones_like(seq_ids, dtype=torch.long)
        seq_attn[:, :prompt_len] = enc["attention_mask"]
        rewards_list: list[float] = []
        group_rewards: dict[str, list[tuple[str, float]]] = {}
        step_tokens = 0
        resp_ids_cpu = seq_ids[:, prompt_len:].cpu().tolist()
        for r_idx, row in enumerate(resp_ids_cpu):
            length = len(row)
            for k, tok in enumerate(row):
                if tok == eos_id:
                    length = k + 1
                    break
            if length < seq_ids.shape[1] - prompt_len:
                seq_attn[r_idx, prompt_len + length :] = 0
            step_tokens += length
            text = tokenizer.decode(row[:length], skip_special_tokens=True)
            rew = 1.0 if same_number(extract_answer(text), expanded_golds[r_idx]) else 0.0
            rewards_list.append(rew)
            group_rewards.setdefault(group_indices[r_idx], []).append((expanded_pids[r_idx], rew))

        step_eff_r = step_all0_r = step_all1_r = 0
        for _, items in group_rewards.items():
            pid = items[0][0]
            g_sz = len(items)
            n_ok = int(sum(r for _, r in items))
            if curriculum is not None:
                curriculum.update(pid, correct_count=n_ok, total_count=g_sz)
            total_rollouts += g_sz
            if n_ok == 0:
                step_all0_r += g_sz
                all0_rollouts += g_sz
            elif n_ok == g_sz:
                step_all1_r += g_sz
                all1_rollouts += g_sz
            else:
                step_eff_r += g_sz
                eff_rollouts += g_sz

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
            norm_adv_by_std_in_grpo=True,
        )

        ref_logp, _ = compute_token_logprobs(
            ref_model, seq_ids, seq_attn, prompt_len, micro_batch_size=args.train_micro_bs, requires_grad=False
        )
        old_logp, _ = compute_token_logprobs(
            model, seq_ids, seq_attn, prompt_len, micro_batch_size=args.train_micro_bs, requires_grad=False
        )

        model.train()
        optimizer.zero_grad(set_to_none=True)
        n_total = seq_ids.shape[0]
        n_mb = math.ceil(n_total / args.train_micro_bs)
        pg_loss_val = 0.0
        kl_val = 0.0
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
            mb_loss = (mb_pg_loss + cur_kl_coef * mb_kl) / n_mb
            mb_loss.backward()
            pg_loss_val += float(mb_pg_loss.detach().item()) / n_mb
            kl_val += float(mb_kl.detach().item()) / n_mb

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
        raw_metrics = {
            "actor/pg_loss": pg_loss_val,
            "actor/kl_loss": kl_val,
            "critic/rewards/mean": float(np.mean(rewards_list)),
            "response_length/mean": step_tokens / max(len(rewards_list), 1),
            "actor/grad_norm": grad_norm,
        }

        vetoed = False
        rolled_back = False
        action = "commit"

        if arm != "bare":
            pre_res = adapter.evaluate_pre_commit(raw_metrics, step=step)
            if not pre_res.commit:
                vetoed = True
                n_vetoes += 1
                action = f"veto:{pre_res.reason}"
                optimizer.zero_grad(set_to_none=True)

        # WeTrain trust-region methods for cumulative KL (avoiding skip-only deadlock).
        if not vetoed and tr_ctrl is not None:
            mean_tok = step_tokens / max(len(rewards_list), 1)
            dec = tr_ctrl.step(step=step, kl=kl_val, mean_tokens=mean_tok)
            cur_kl_coef = dec.kl_coef
            cur_lr = dec.lr
            set_optimizer_lr(optimizer, cur_lr)
            if dec.should_rollback:
                optimizer.zero_grad(set_to_none=True)
                if anchor_state is not None:
                    restore_state_cpu(model, anchor_state)
                optimizer.state.clear()
                rolled_back = True
                n_rollbacks += 1
                action = f"rb->s{anchor_step}({dec.reason})"
            else:
                if dec.action == "damp":
                    n_damp_events += 1
                action = dec.action if dec.action != "damp" else f"damp({dec.reason})"
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if dec.should_save_anchor:
                    anchor_state = clone_state_cpu(model)
                    anchor_step = step
        elif not vetoed and arm in ("curr_adaptive_kl", "curr_anchor_rollback"):
            if arm == "curr_anchor_rollback" and math.isfinite(kl_val) and kl_val > args.hard_kl:
                # Roll back to last healthy anchor so policy genuinely returns inside trust region.
                optimizer.zero_grad(set_to_none=True)
                if anchor_state is not None:
                    restore_state_cpu(model, anchor_state)
                # Reset AdamW momentum so stale drift velocity doesn't push right back out.
                optimizer.state.clear()
                cur_kl_coef = min(cur_kl_coef * 2.0, args.max_kl_coef)
                cur_lr = max(cur_lr * 0.65, args.lr * 0.25)
                set_optimizer_lr(optimizer, cur_lr)
                rolled_back = True
                n_rollbacks += 1
                action = f"rollback->s{anchor_step}"
            else:
                # Smooth adaptive KL-coef & LR damping in the soft trust-region band.
                if math.isfinite(kl_val) and kl_val > args.soft_kl:
                    cur_kl_coef = min(cur_kl_coef * 1.4, args.max_kl_coef)
                    cur_lr = max(cur_lr * 0.85, args.lr * 0.25)
                    set_optimizer_lr(optimizer, cur_lr)
                    n_damp_events += 1
                    action = "damp"
                elif math.isfinite(kl_val) and kl_val < args.soft_kl * 0.5:
                    cur_kl_coef = max(cur_kl_coef / 1.15, args.kl_coef)
                    cur_lr = min(cur_lr * 1.05, args.lr)
                    set_optimizer_lr(optimizer, cur_lr)

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if arm == "curr_anchor_rollback" and math.isfinite(kl_val) and kl_val <= args.soft_kl * 1.2:
                    if step % 2 == 0 or anchor_step == 0:
                        anchor_state = clone_state_cpu(model)
                        anchor_step = step
        elif not vetoed:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if arm != "bare":
            adapter.report_verl_step(raw_metrics, step=step)

        if math.isfinite(kl_val):
            kl_history.append(kl_val)

        dt = time.perf_counter() - t_step
        row = {
            "step": step,
            "reward_mean": round(float(np.mean(rewards_list)), 4),
            "kl": round(kl_val, 5),
            "kl_coef": round(cur_kl_coef, 4),
            "lr": round(cur_lr, 8),
            "eff_r": round(step_eff_r / max(len(rewards_list), 1), 4),
            "mean_tokens": round(step_tokens / max(len(rewards_list), 1), 1),
            "vetoed": vetoed,
            "rolled_back": rolled_back,
            "action": action,
            "step_s": round(dt, 2),
        }
        step_logs.append(row)
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            print(
                f"[{run_id}] st {step:02d}/{args.steps} rew={row['reward_mean']:.3f} "
                f"eff={row['eff_r']:.2f} kl={row['kl']:.4f} kc={row['kl_coef']:.3f} "
                f"lr={row['lr']:.1e} tok={row['mean_tokens']:.0f} act={action} t={dt:.1f}s",
                flush=True,
            )

    train_wall_s = time.perf_counter() - t_start
    final_metrics = evaluate_gsm8k(
        model, tokenizer, eval_items, max_new_tokens=args.eval_max_tokens, batch_size=args.eval_batch_size
    )
    summary = {
        "arm": arm,
        "seed": seed,
        "model_path": args.model_path,
        "steps": args.steps,
        "pool_size": args.pool_size,
        "rollouts_per_step": args.rollouts_per_step,
        "base_acc": base_metrics["accuracy"],
        "final_acc": final_metrics["accuracy"],
        "delta_pp": (final_metrics["accuracy"] - base_metrics["accuracy"]) * 100.0,
        "final_mean_tokens": final_metrics["mean_tokens"],
        "final_trunc_rate": final_metrics["truncation_rate"],
        "effective_rollout_ratio": eff_rollouts / max(total_rollouts, 1),
        "all0_rollout_ratio": all0_rollouts / max(total_rollouts, 1),
        "all1_rollout_ratio": all1_rollouts / max(total_rollouts, 1),
        "mean_kl": float(np.mean(kl_history)) if kl_history else float("nan"),
        "max_kl_seen": float(np.max(kl_history)) if kl_history else float("nan"),
        "n_vetoes": n_vetoes,
        "n_rollbacks": n_rollbacks,
        "n_damp_events": n_damp_events,
        "train_wall_s": train_wall_s,
        "steps_log": step_logs,
    }
    (out_dir / f"{run_id}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"==> DONE {run_id}: base={base_metrics['accuracy']*100:.2f}% final={final_metrics['accuracy']*100:.2f}% "
        f"(d={summary['delta_pp']:+.2f} pp) eff={summary['effective_rollout_ratio']*100:.1f}% "
        f"kl={summary['mean_kl']:.4f}(max={summary['max_kl_seen']:.3f}) "
        f"tok={final_metrics['mean_tokens']:.1f} trunc={final_metrics['truncation_rate']*100:.1f}% "
        f"veto={n_vetoes} rb={n_rollbacks} damp={n_damp_events} wall={train_wall_s:.1f}s",
        flush=True,
    )
    del model, optimizer, ref_logp, advantages, old_logp, anchor_state
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="05b")
    parser.add_argument("--model-path", required=True, help="Local model directory or compatible model ID")
    parser.add_argument("--out-dir", default="artifacts/scale_agent/results/verl_kl_methods_05b")
    parser.add_argument("--arms", default="bare,curr_hard_veto,curr_adaptive_kl,curr_anchor_rollback")
    parser.add_argument("--seeds", default="42,43,44")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--pool-size", type=int, default=48)
    parser.add_argument("--eval-size", type=int, default=200)
    parser.add_argument("--rollouts-per-step", type=int, default=36)
    parser.add_argument("--bare-g", type=int, default=6)
    parser.add_argument("--min-g", type=int, default=4)
    parser.add_argument("--max-g", type=int, default=8)
    parser.add_argument("--exploration-bonus", type=float, default=0.15)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--max-kl-coef", type=float, default=0.20)
    parser.add_argument("--soft-kl", type=float, default=0.05)
    parser.add_argument("--hard-kl", type=float, default=0.10)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--eval-max-tokens", type=int, default=384)
    parser.add_argument("--train-micro-bs", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--log-every", type=int, default=5)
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
    eval_items = [(format_prompt(tokenizer, ex["question"]), gold_answer(ex["answer"])) for ex in test_ds]

    device = torch.device("cuda:0")
    ref_model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    base_metrics = evaluate_gsm8k(
        ref_model, tokenizer, eval_items, max_new_tokens=args.eval_max_tokens, batch_size=args.eval_batch_size
    )
    print(
        f"BASE ({args.tag}, n={base_metrics['total']}): acc={base_metrics['accuracy']*100:.2f}% "
        f"tok={base_metrics['mean_tokens']:.1f} trunc={base_metrics['truncation_rate']*100:.1f}%",
        flush=True,
    )
    (out_dir / "base_eval.json").write_text(json.dumps(base_metrics, indent=2), encoding="utf-8")

    for seed in seeds:
        for arm in arms:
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


if __name__ == "__main__":
    main()
