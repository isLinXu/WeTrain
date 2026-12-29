#!/usr/bin/env python3
"""P1 Real SmolLM2 CollapseSpectralMonitor AUROC + Tier-2 ICVL gate evaluation & Dr. GRPO Study.

Addresses two remaining peer-review gaps honestly at local scale:
1. Part A (Tier-1 local SmolLM2-135M on cached MATH-500 prompts, MPS or CPU):
   Generates 20 real multi-step rollout trajectories (10 healthy diverse sampling vs.
   10 annealing-to-greedy mode-collapsing trajectories). Measures REAL token-level policy
   entropy and REAL generated text compression/4-gram diversity, computing exact AUROC
   (at steps 6, 8, 10), healthy FPR, lead time, and CPU latency of CollapseSpectralMonitor.
2. Part B (Tier-2 controlled mechanistic PyTorch Transformer/GRU benchmark, 5 seeds, CPU):
   Multi-step verifiable-reward reasoning task (L=8 binary decisions, R=1 iff >=6 match)
   using the REAL WeTrain icvl_core module (CriticCalibrationGate, compute_token_level_gae,
   compute_gated_hybrid_advantages, locate_counterfactual_error_step).
   Strictly Iso-Rollout (G=8, 2-fold zero-leakage verified).
   Compares 6 arms:
     - grpo
     - dr_grpo (std-free, length-constant Dr. GRPO; Liu et al., 2025)
     - icvl_uncond_k0 (ablation k=0)
     - wetrain_icvl_active (two-fold critic subject to the gate, which may keep alpha at zero)
     - icvl_corrupted_ungated (miscalibrated critic forced alpha=0.50 -> negative transfer)
     - wetrain_corrupted_gated (same miscalibrated critic -> CriticCalibrationGate clamps alpha=0.0!)

NOTE: Part B is a compact Tier-2 mechanistic study, NOT a substitute for 35B MoE cloud PyTRIO.

Usage:
    See arxiv_repro/README.md for the launcher.
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
from pathlib import Path
from time import perf_counter
from typing import Any

import icvl_core
import numpy as np
import torch
import torch.nn.functional as F
from local_inputs import snapshots
from torch import nn

from wetrain.agents.collapse_monitor import CollapseSpectralMonitor

OUT_PATH = Path("results_p1_icvl_and_collapse.json")


def _exact_auroc(labels: list[int], scores: list[float]) -> float:
    """Compute exact Mann-Whitney U AUROC (higher score = more likely label 1)."""
    pos = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def _paired_bootstrap_perm(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = diffs[idx].mean(axis=1)
    lo, hi = np.quantile(bm, [0.025, 0.975])
    obs = float(diffs.mean())
    cnt = 0
    for mask in range(1 << n):
        signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(n)])
        if abs(float((diffs * signs).mean())) >= abs(obs) - 1e-12:
            cnt += 1
    return {
        "mean_diff": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "exact_perm_p": round(cnt / (1 << n), 5),
    }


# =============================================================================
# PART A: Real SmolLM2-135M CollapseSpectralMonitor AUROC (MATH-500 prompts)
# =============================================================================
def run_real_collapse_auroc() -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    MATH500_SNAPSHOT, SMOLLM2_SNAPSHOT = snapshots()
    rows = [json.loads(line) for line in MATH500_SNAPSHOT.read_text().splitlines() if line.strip()]
    prompts = [f"Solve step by step:\n{r['problem']}\nSolution:" for r in rows[:10]]

    tok = AutoTokenizer.from_pretrained(str(SMOLLM2_SNAPSHOT), local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(SMOLLM2_SNAPSHOT), local_files_only=True).to(dev)
    model.eval()

    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=96).to(dev)
    steps = 10
    max_new = 48
    # Annealing temperatures simulating RLVR entropy collapse vs. healthy exploration
    collapse_temps = [0.90, 0.80, 0.65, 0.50, 0.35, 0.25, 0.16, 0.10, 0.06, 0.03]

    def sample_batch(temp: float, rep_penalty: float, seed_off: int) -> tuple[list[str], list[float]]:
        torch.manual_seed(700 + seed_off)
        input_ids = enc["input_ids"].clone()
        attn = enc["attention_mask"].clone()
        ent_sums = torch.zeros(input_ids.size(0), device=dev)
        gen_tokens: list[list[int]] = [[] for _ in range(input_ids.size(0))]

        with torch.no_grad():
            for _ in range(max_new):
                out = model(input_ids=input_ids, attention_mask=attn)
                logits = out.logits[:, -1, :].float()
                if rep_penalty > 1.0:
                    for b in range(logits.size(0)):
                        if gen_tokens[b]:
                            seen = torch.tensor(list(set(gen_tokens[b])), device=dev, dtype=torch.long)
                            vals = logits[b, seen]
                            logits[b, seen] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
                scaled = logits / max(temp, 1e-3)
                log_p = F.log_softmax(scaled, dim=-1)
                p = log_p.exp()
                ent = -(p * log_p).sum(dim=-1)
                ent_sums += ent
                if temp <= 0.05:
                    nxt = scaled.argmax(dim=-1)
                else:
                    probs_cpu = p.cpu()
                    nxt = torch.multinomial(probs_cpu, num_samples=1).squeeze(-1).to(dev)
                for b in range(input_ids.size(0)):
                    gen_tokens[b].append(int(nxt[b].item()))
                input_ids = torch.cat([input_ids, nxt.unsqueeze(-1)], dim=-1)
                attn = torch.cat([attn, torch.ones((input_ids.size(0), 1), device=dev, dtype=attn.dtype)], dim=-1)

        texts = [tok.decode(t, skip_special_tokens=True) for t in gen_tokens]
        mean_ents = (ent_sums / max_new).cpu().tolist()
        return texts, mean_ents

    healthy_monitors = [CollapseSpectralMonitor() for _ in range(10)]
    collapse_monitors = [CollapseSpectralMonitor() for _ in range(10)]
    per_step_records: dict[int, dict[str, list[Any]]] = {
        s: {"labels": [], "score_neg_ent": [], "score_neg_comp": [], "score_neg_4g": [], "score_sev": []}
        for s in range(1, steps + 1)
    }
    healthy_fp = 0
    healthy_obs = 0
    latencies_ms: list[float] = []
    first_warn = [None] * 10
    first_crit = [None] * 10
    first_loop_end = [None] * 10

    for s in range(1, steps + 1):
        h_texts, h_ents = sample_batch(temp=0.90, rep_penalty=1.12, seed_off=s * 17)
        c_texts, c_ents = sample_batch(temp=collapse_temps[s - 1], rep_penalty=1.0, seed_off=s * 31)

        for i in range(10):
            t0 = perf_counter()
            hr = healthy_monitors[i].observe(step=s, entropy=h_ents[i], rollout_texts=[h_texts[i]])
            latencies_ms.append((perf_counter() - t0) * 1000.0)
            healthy_obs += 1
            if hr.severity != "healthy":
                healthy_fp += 1
            sev_map = {"healthy": 0.0, "warning": 1.0, "critical": 2.0}
            per_step_records[s]["labels"].append(0)
            per_step_records[s]["score_neg_ent"].append(-hr.metrics.get("entropy", 1.0))
            per_step_records[s]["score_neg_comp"].append(-hr.metrics.get("mean_compression_ratio", 1.0))
            per_step_records[s]["score_neg_4g"].append(-hr.metrics.get("mean_distinct_4gram", 1.0))
            per_step_records[s]["score_sev"].append(sev_map[hr.severity])

            t0 = perf_counter()
            cr = collapse_monitors[i].observe(step=s, entropy=c_ents[i], rollout_texts=[c_texts[i]])
            latencies_ms.append((perf_counter() - t0) * 1000.0)
            if first_warn[i] is None and cr.severity in ("warning", "critical"):
                first_warn[i] = s
            if first_crit[i] is None and cr.severity == "critical":
                first_crit[i] = s
            if first_loop_end[i] is None and c_ents[i] < 0.25:
                first_loop_end[i] = s
            per_step_records[s]["labels"].append(1)
            per_step_records[s]["score_neg_ent"].append(-cr.metrics.get("entropy", 1.0))
            per_step_records[s]["score_neg_comp"].append(-cr.metrics.get("mean_compression_ratio", 1.0))
            per_step_records[s]["score_neg_4g"].append(-cr.metrics.get("mean_distinct_4gram", 1.0))
            per_step_records[s]["score_sev"].append(sev_map[cr.severity])

        print(
            f"  [SmolLM2 Collapse step={s:2d}] H_healthy={statistics.mean(h_ents):.3f} "
            f"H_collapse={statistics.mean(c_ents):.3f} "
            f"4g_h={-statistics.mean(per_step_records[s]['score_neg_4g'][0::2]):.3f} "
            f"4g_c={-statistics.mean(per_step_records[s]['score_neg_4g'][1::2]):.3f}",
            flush=True,
        )

    auroc_by_step = {}
    for s in (4, 6, 8, 10):
        r = per_step_records[s]
        auroc_by_step[f"step_{s}"] = {
            "entropy_auroc": round(_exact_auroc(r["labels"], r["score_neg_ent"]), 4),
            "compression_auroc": round(_exact_auroc(r["labels"], r["score_neg_comp"]), 4),
            "distinct_4gram_auroc": round(_exact_auroc(r["labels"], r["score_neg_4g"]), 4),
            "monitor_severity_auroc": round(_exact_auroc(r["labels"], r["score_sev"]), 4),
        }

    # Warning step & critical step summary
    warn_detected = [w for w in first_warn if w is not None]
    crit_detected = [c for c in first_crit if c is not None]
    leads = [steps - w for w in warn_detected]  # steps before final greedy collapse step 10
    return {
        "model": f"HuggingFaceTB/SmolLM2-135M (local {dev}, real logits & generations)",
        "prompts": "10 real MATH-500 prompts (20 paired trajectories, 10 steps each, 48 new tokens)",
        "healthy_step_fpr_pct": round(healthy_fp / max(healthy_obs, 1) * 100.0, 2),
        "collapse_warn_detection_rate_pct": round(len(warn_detected) / 10.0 * 100.0, 1),
        "collapse_crit_detection_rate_pct": round(len(crit_detected) / 10.0 * 100.0, 1),
        "mean_first_warn_step": round(statistics.mean(warn_detected), 2) if warn_detected else None,
        "mean_first_crit_step": round(statistics.mean(crit_detected), 2) if crit_detected else None,
        "mean_lead_time_before_step10": round(statistics.mean(leads), 2) if leads else None,
        "auroc_by_step": auroc_by_step,
        "monitor_latency_ms_mean": round(statistics.mean(latencies_ms), 4),
    }


# =============================================================================
# PART B: Tier-2 ICVL gate evaluation + Dr. GRPO + Safe Fallback (5 seeds)
# =============================================================================
class ReasoningActor(nn.Module):
    """Compact autoregressive binary-step reasoning policy (L=8 steps)."""

    def __init__(self, n_prompts: int = 32, p_dim: int = 12, hidden: int = 48, seq_len: int = 8) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.prompt_enc = nn.Linear(p_dim, hidden)
        self.tok_emb = nn.Embedding(3, hidden)  # 0=bit0, 1=bit1, 2=BOS
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 2)

    def forward_logits(self, x_prompt: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits for actions shape [B, L]."""
        bsz, l_len = actions.shape
        h0 = torch.tanh(self.prompt_enc(x_prompt)).unsqueeze(0)
        bos = torch.full((bsz, 1), 2, dtype=torch.long, device=actions.device)
        inp_tok = torch.cat([bos, actions[:, :-1]], dim=1)
        out, _ = self.gru(self.tok_emb(inp_tok), h0)
        return self.head(out)

    @torch.no_grad()
    def sample_group(self, x_prompt: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample G trajectories for one prompt tensor [p_dim]."""
        xp = x_prompt.unsqueeze(0).expand(group_size, -1)
        h = torch.tanh(self.prompt_enc(xp)).unsqueeze(0)
        prev = torch.full((group_size, 1), 2, dtype=torch.long)
        acts = []
        lps = []
        for _ in range(self.seq_len):
            out, h = self.gru(self.tok_emb(prev), h)
            logits = self.head(out[:, 0, :])
            log_p = F.log_softmax(logits, dim=-1)
            probs = log_p.exp()
            a = torch.multinomial(probs, num_samples=1).squeeze(-1)
            acts.append(a)
            lps.append(log_p.gather(-1, a.unsqueeze(-1)).squeeze(-1))
            prev = a.unsqueeze(-1)
        return torch.stack(acts, dim=1), torch.stack(lps, dim=1)


class InContextValueCritic(nn.Module):
    """2-Fold ICVL Critic predicting P(R=1 | prompt, prefix_{<=t}, I_fold) at each step."""

    def __init__(self, p_dim: int = 12, hidden: int = 48, seq_len: int = 8) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.ctx_proj = nn.Linear(p_dim + 2, hidden)  # prompt + (ref_mean_reward, num_refs_norm)
        self.ref_enc = nn.Linear(seq_len + 1, hidden)  # sibling trajectory bits + sibling reward
        self.tok_emb = nn.Embedding(3, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.val_head = nn.Linear(hidden * 2, 1)

    def forward_values(
        self,
        x_prompt: torch.Tensor,  # [B, p_dim]
        actions: torch.Tensor,  # [B, L]
        ref_acts: torch.Tensor,  # [B, K, L] (float 0/1), K=0 allowed
        ref_rewards: torch.Tensor,  # [B, K]
        use_refs: bool = True,
    ) -> torch.Tensor:
        bsz, l_len = actions.shape
        if use_refs and ref_acts.size(1) > 0:
            rm = ref_rewards.mean(dim=-1, keepdim=True)
            k_norm = torch.full_like(rm, float(ref_acts.size(1)) / 4.0)
            ref_feat = torch.cat([ref_acts, ref_rewards.unsqueeze(-1)], dim=-1)  # [B, K, L+1]
            ref_emb = F.relu(self.ref_enc(ref_feat)).mean(dim=1)  # [B, H]
        else:
            rm = torch.full((bsz, 1), 0.5)
            k_norm = torch.zeros((bsz, 1))
            ref_emb = torch.zeros((bsz, self.val_head.in_features // 2))

        h0 = torch.tanh(self.ctx_proj(torch.cat([x_prompt, rm, k_norm], dim=-1))).unsqueeze(0)
        inp_tok = actions  # V(s_{t+1}) after taking action a_t (prefix includes a_0..a_t)
        out, _ = self.gru(self.tok_emb(inp_tok), h0)  # [B, L, H]
        ref_exp = ref_emb.unsqueeze(1).expand(-1, l_len, -1)
        logits = self.val_head(torch.cat([out, ref_exp], dim=-1)).squeeze(-1)
        return logits  # [B, L]


def _make_reasoning_prompts(
    seed: int, n_train: int = 80, n_val: int = 32, n_eval: int = 64, p_dim: int = 12, seq_len: int = 8
) -> dict[str, Any]:
    g = torch.Generator().manual_seed(seed)
    w_task = torch.randn(p_dim, seq_len, generator=g)

    def gen(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(n, p_dim, generator=g)
        y_star = (x @ w_task > 0).long()
        return x, y_star

    tr_x, tr_y = gen(n_train)
    va_x, va_y = gen(n_val)
    ev_x, ev_y = gen(n_eval)
    return {"train": (tr_x, tr_y), "val": (va_x, va_y), "eval": (ev_x, ev_y), "w_task": w_task}


def _reward_fn(actions: torch.Tensor, y_star: torch.Tensor, min_matches: int = 6) -> torch.Tensor:
    matches = (actions == y_star.unsqueeze(0)).sum(dim=-1)
    return (matches >= min_matches).float()


def _build_two_fold_tensors(acts: torch.Tensor, rewards: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Strictly leakage-free 2-fold cross-conditioning (asserts target_idx not in ref_indices)."""
    g = acts.size(0)
    mid = g // 2
    ref_acts_list = []
    ref_rew_list = []
    leak_checks = 0
    for i in range(g):
        ref_idx = list(range(mid, g)) if i < mid else list(range(0, mid))
        assert i not in ref_idx
        leak_checks += 1
        ref_acts_list.append(acts[ref_idx].float())
        ref_rew_list.append(rewards[ref_idx])
    return torch.stack(ref_acts_list, dim=0), torch.stack(ref_rew_list, dim=0), leak_checks


def run_icvl_alpha_active_study(seeds: tuple[int, ...] = (10, 11, 12, 13, 14)) -> dict[str, Any]:
    arms = (
        "grpo",
        "dr_grpo",
        "icvl_uncond_k0",
        "wetrain_icvl_active",
        "icvl_corrupted_ungated",
        "wetrain_corrupted_gated",
    )
    seq_len = 8
    g_size = 8
    actor_steps = 30
    batch_prompts = 8

    eval_pass: dict[str, list[float]] = {a: [] for a in arms}
    eval_bit_acc: dict[str, list[float]] = {a: [] for a in arms}
    critic_briers: list[float] = []
    critic_seps: list[float] = []
    critic_alphas: list[float] = []
    k0_briers: list[float] = []
    k0_seps: list[float] = []
    corrupt_briers: list[float] = []
    corrupt_seps: list[float] = []
    corrupt_gated_alphas: list[float] = []
    loc_hits = 0
    loc_total = 0
    total_leak_checks = 0

    def run_seed(seed: int):
        nonlocal loc_total, loc_hits
        data = _make_reasoning_prompts(seed=seed)
        tr_x, tr_y = data["train"]
        va_x, va_y = data["val"]
        ev_x, ev_y = data["eval"]

        torch.manual_seed(seed + 500)
        init_actor = ReasoningActor(p_dim=12, hidden=48, seq_len=seq_len)
        init_actor_state = copy.deepcopy(init_actor.state_dict())

        # Helper to collect offline rollouts for Stage 1 critic training & validation
        def collect_rollouts(actor: ReasoningActor, xs: torch.Tensor, ys: torch.Tensor, s_seed: int):
            torch.manual_seed(s_seed)
            out_x, out_a, out_r, out_ra, out_rr = [], [], [], [], []
            nonlocal total_leak_checks
            for i in range(len(xs)):
                acts, _ = actor.sample_group(xs[i], g_size)
                rews = _reward_fn(acts, ys[i])
                ra, rr, lc = _build_two_fold_tensors(acts, rews)
                total_leak_checks += lc
                out_x.append(xs[i].unsqueeze(0).expand(g_size, -1))
                out_a.append(acts)
                out_r.append(rews)
                out_ra.append(ra)
                out_rr.append(rr)
            return (
                torch.cat(out_x, 0),
                torch.cat(out_a, 0),
                torch.cat(out_r, 0),
                torch.cat(out_ra, 0),
                torch.cat(out_rr, 0),
            )

        # Stage 1: Offline pretrain 2-Fold ICVL Critic (use_refs=True) & Unconditioned Critic (k=0)
        tr_cx, tr_ca, tr_cr, tr_cra, tr_crr = collect_rollouts(init_actor, tr_x, tr_y, seed + 1000)
        va_cx, va_ca, va_cr, va_cra, va_crr = collect_rollouts(init_actor, va_x, va_y, seed + 2000)

        def train_critic(
            use_refs: bool, flip_labels: bool = False, epochs: int = 18
        ) -> tuple[InContextValueCritic, float, float]:
            torch.manual_seed(seed + (900 if use_refs else 800))
            crit = InContextValueCritic(p_dim=12, hidden=48, seq_len=seq_len)
            opt_c = torch.optim.AdamW(crit.parameters(), lr=4e-3)
            tgt = (1.0 - tr_cr) if flip_labels else tr_cr
            for _ in range(epochs):
                perm = torch.randperm(len(tr_cx))
                for start in range(0, len(tr_cx), 128):
                    idx = perm[start : start + 128]
                    opt_c.zero_grad()
                    logits = crit.forward_values(tr_cx[idx], tr_ca[idx], tr_cra[idx], tr_crr[idx], use_refs=use_refs)
                    y_rep = tgt[idx].unsqueeze(-1).expand(-1, seq_len)
                    loss = F.binary_cross_entropy_with_logits(logits, y_rep)
                    loss.backward()
                    opt_c.step()
            # Evaluate calibration on TRUE unseen held-out validation rollouts (never flipped!)
            with torch.no_grad():
                vl = crit.forward_values(va_cx, va_ca, va_cra, va_crr, use_refs=use_refs)
                vp = torch.sigmoid(vl)
                vy = va_cr.unsqueeze(-1).expand(-1, seq_len)
                brier = float(((vp - vy) ** 2).mean().item())
                v_pos = float(vp[va_cr >= 0.5].mean().item()) if (va_cr >= 0.5).any() else 0.5
                v_neg = float(vp[va_cr < 0.5].mean().item()) if (va_cr < 0.5).any() else 0.5
                sep = v_pos - v_neg
            return crit, brier, sep

        crit_cal, cal_brier, cal_sep = train_critic(use_refs=True, flip_labels=False, epochs=24)
        crit_k0, k0_b, k0_s = train_critic(use_refs=False, flip_labels=False, epochs=24)
        crit_bad, bad_b, bad_s = train_critic(use_refs=True, flip_labels=True, epochs=18)

        gate = icvl_core.CriticCalibrationGate(max_val_brier=0.22, min_value_separation=0.12, max_alpha=0.50)
        dec_cal = gate.evaluate(val_brier=cal_brier, val_separation=cal_sep)
        dec_bad = gate.evaluate(val_brier=bad_b, val_separation=bad_s)
        critic_briers.append(cal_brier)
        critic_seps.append(cal_sep)
        critic_alphas.append(dec_cal.alpha)
        k0_briers.append(k0_b)
        k0_seps.append(k0_s)
        corrupt_briers.append(bad_b)
        corrupt_seps.append(bad_s)
        corrupt_gated_alphas.append(dec_bad.alpha)

        # Counterfactual single-bit error localization test using REAL calibrated critic!
        with torch.no_grad():
            for idx in range(len(va_x)):
                y_gold = va_y[idx]
                # Start from exact correct trajectory, flip step t*=4 -> measure argmin Delta V_t
                a_bad = y_gold.clone()
                t_err = 4
                a_bad[t_err] = 1 - a_bad[t_err]
                # Use sibling fold from va_cra/va_crr of that prompt
                ref_a = va_cra[idx * g_size].unsqueeze(0)
                ref_r = va_crr[idx * g_size].unsqueeze(0)
                v_bad = torch.sigmoid(
                    crit_cal.forward_values(va_x[idx : idx + 1], a_bad.unsqueeze(0), ref_a, ref_r, use_refs=True)
                )[0].tolist()
                pred_t, _ = icvl_core.locate_counterfactual_error_step(v_bad)
                loc_total += 1
                if abs(pred_t - t_err) <= 1:
                    loc_hits += 1

        # Stage 2: Online RL across 6 arms (strictly Iso-Rollout G=8)
        for arm in arms:
            actor = ReasoningActor(p_dim=12, hidden=48, seq_len=seq_len)
            actor.load_state_dict(init_actor_state)
            opt_a = torch.optim.AdamW(actor.parameters(), lr=8e-3)

            for step in range(actor_steps):
                torch.manual_seed(seed * 1000 + step)
                p_idxs = torch.randperm(len(tr_x))[:batch_prompts]
                opt_a.zero_grad()

                all_acts, all_old_lps, all_x, all_advs = [], [], [], []
                for pi in p_idxs:
                    xp = tr_x[pi]
                    yp = tr_y[pi]
                    acts, old_lps = actor.sample_group(xp, g_size)
                    rews = _reward_fn(acts, yp)
                    r_mean = float(rews.mean().item())
                    r_std = float(rews.std(unbiased=False).item())
                    if arm != "dr_grpo" and r_std < 1e-6:
                        continue
                    if arm == "dr_grpo" and float(rews.max().item() - rews.min().item()) < 1e-6:
                        continue

                    if arm == "grpo":
                        seq_adv = ((rews - r_mean) / (r_std + 1e-6)).tolist()
                        tok_adv = [[a] * seq_len for a in seq_adv]
                    elif arm == "dr_grpo":
                        # Dr. GRPO: remove std normalization & divide by constant seq_len
                        seq_adv = (rews - r_mean).tolist()
                        tok_adv = [[a] * seq_len for a in seq_adv]
                    else:
                        seq_adv = ((rews - r_mean) / (r_std + 1e-6)).tolist()
                        ra, rr, _ = _build_two_fold_tensors(acts, rews)
                        crit_use = (
                            crit_cal
                            if arm == "wetrain_icvl_active"
                            else (crit_k0 if arm == "icvl_uncond_k0" else crit_bad)
                        )
                        use_refs = arm != "icvl_uncond_k0"
                        with torch.no_grad():
                            vs = torch.sigmoid(
                                crit_use.forward_values(
                                    xp.unsqueeze(0).expand(g_size, -1), acts, ra, rr, use_refs=use_refs
                                )
                            ).tolist()
                        icvl_tok = [
                            icvl_core.compute_token_level_gae(
                                vs[i], terminal_reward=float(rews[i].item()), gamma=1.0, lam=0.0
                            )
                            for i in range(g_size)
                        ]
                        if arm == "icvl_uncond_k0":
                            alpha_use = 0.50
                        elif arm == "wetrain_icvl_active":
                            alpha_use = dec_cal.alpha  # > 0.0 when calibrated!
                        elif arm == "icvl_corrupted_ungated":
                            alpha_use = 0.50
                        else:  # wetrain_corrupted_gated
                            alpha_use = dec_bad.alpha  # automatically 0.0!
                        tok_adv = icvl_core.compute_gated_hybrid_advantages(
                            grpo_seq_advantages=seq_adv,
                            icvl_token_advantages=icvl_tok,
                            sampling_logprobs=old_lps.tolist(),
                            alpha=alpha_use,
                            surprisal_beta=0.25 if arm.startswith("wetrain") else 0.0,
                        )

                    all_acts.append(acts)
                    all_old_lps.append(old_lps)
                    all_x.append(xp.unsqueeze(0).expand(g_size, -1))
                    all_advs.extend(tok_adv)

                if not all_acts:
                    continue
                bx = torch.cat(all_x, 0)
                ba = torch.cat(all_acts, 0)
                bold = torch.cat(all_old_lps, 0)
                badv = torch.tensor(all_advs, dtype=torch.float32)

                logits = actor.forward_logits(bx, ba)
                cur_lp = F.log_softmax(logits, dim=-1).gather(-1, ba.unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp((cur_lp - bold).clamp(-10.0, 10.0))
                obj = torch.minimum(ratio * badv, torch.clamp(ratio, 0.8, 1.28) * badv)
                loss = -obj.mean() if arm != "dr_grpo" else -(obj.sum() / (obj.size(0) * seq_len))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                opt_a.step()

            # Held-out evaluation (greedy decoding!)
            with torch.no_grad():
                passes, bits = [], []
                for i in range(len(ev_x)):
                    h = torch.tanh(actor.prompt_enc(ev_x[i : i + 1])).unsqueeze(0)
                    prev = torch.tensor([[2]], dtype=torch.long)
                    preds = []
                    for _ in range(seq_len):
                        out, h = actor.gru(actor.tok_emb(prev), h)
                        a = actor.head(out[:, 0, :]).argmax(dim=-1)
                        preds.append(int(a.item()))
                        prev = a.unsqueeze(-1)
                    pt = torch.tensor(preds)
                    m = int((pt == ev_y[i]).sum().item())
                    passes.append(1.0 if m >= 6 else 0.0)
                    bits.append(m / seq_len)
            eval_pass[arm].append(statistics.mean(passes) * 100.0)
            eval_bit_acc[arm].append(statistics.mean(bits) * 100.0)
        print(
            f"  [ICVL seed={seed}] cal(B={cal_brier:.3f},sep={cal_sep:.3f},α={dec_cal.alpha:.3f}) "
            f"bad(B={bad_b:.3f},sep={bad_s:.3f},α={dec_bad.alpha:.3f}) | "
            f"GRPO={eval_pass['grpo'][-1]:.1f}% DrGRPO={eval_pass['dr_grpo'][-1]:.1f}% "
            f"Active={eval_pass['wetrain_icvl_active'][-1]:.1f}% "
            f"BadUngated={eval_pass['icvl_corrupted_ungated'][-1]:.1f}% "
            f"BadGated={eval_pass['wetrain_corrupted_gated'][-1]:.1f}%",
            flush=True,
        )

    for seed in seeds:
        run_seed(seed)

    return {
        "scope": "Tier-2 compact PyTorch autoregressive reasoning policy (NOT 35B MoE cloud PyTRIO)",
        "seeds": seeds,
        "zero_leakage_assertions_passed": total_leak_checks,
        "critic_calibration": {
            "calibrated_2fold": {
                "val_brier_mean": round(statistics.mean(critic_briers), 4),
                "val_sep_mean": round(statistics.mean(critic_seps), 4),
                "alpha_mean": round(statistics.mean(critic_alphas), 4),
                "activated_seeds": sum(1 for a in critic_alphas if a > 0),
            },
            "uncond_k0": {
                "val_brier_mean": round(statistics.mean(k0_briers), 4),
                "val_sep_mean": round(statistics.mean(k0_seps), 4),
            },
            "corrupted_flipped": {
                "val_brier_mean": round(statistics.mean(corrupt_briers), 4),
                "val_sep_mean": round(statistics.mean(corrupt_seps), 4),
                "gated_alpha_mean": round(statistics.mean(corrupt_gated_alphas), 4),
                "blocked_seeds": sum(1 for a in corrupt_gated_alphas if a == 0.0),
            },
            "counterfactual_error_loc_pm1_acc_pct": round(loc_hits / max(loc_total, 1) * 100.0, 2),
        },
        "eval_pass_rate_pct": {
            a: {"mean": round(statistics.mean(v), 2), "std": round(statistics.stdev(v), 2)}
            for a, v in eval_pass.items()
        },
        "eval_bit_acc_pct": {
            a: {"mean": round(statistics.mean(v), 2), "std": round(statistics.stdev(v), 2)}
            for a, v in eval_bit_acc.items()
        },
        "paired_active_vs": {
            b: _paired_bootstrap_perm(eval_pass["wetrain_icvl_active"], eval_pass[b])
            for b in ("grpo", "dr_grpo", "icvl_uncond_k0", "icvl_corrupted_ungated")
        },
        "paired_bad_gated_vs_ungated": _paired_bootstrap_perm(
            eval_pass["wetrain_corrupted_gated"], eval_pass["icvl_corrupted_ungated"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-only", action="store_true")
    if parser.parse_args().synthetic_only:
        result = run_icvl_alpha_active_study()
        Path("results_sparse.json").write_text(json.dumps(result, indent=2))
        return
    print("1/2 Running Real SmolLM2-135M CollapseSpectralMonitor AUROC...", flush=True)
    collapse = run_real_collapse_auroc()
    print("2/2 Running Tier-2 ICVL gate evaluation + Dr. GRPO (5 seeds)...", flush=True)
    icvl = run_icvl_alpha_active_study()
    payload = {"smollm2_collapse_auroc": collapse, "tier2_icvl_alpha_active": icvl}
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {OUT_PATH}")
    print("\n=== COLLAPSE AUROC SUMMARY ===")
    print(json.dumps(collapse, indent=2))
    print("\n=== TIER-2 ICVL GATE SUMMARY ===")
    print(json.dumps(icvl, indent=2))


if __name__ == "__main__":
    main()
