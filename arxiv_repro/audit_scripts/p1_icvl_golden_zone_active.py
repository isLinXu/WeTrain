#!/usr/bin/env python3
"""Balanced synthetic ICVL calibration study with five default seeds.

Measure gate activation for both the fitted critic and a flipped-label control.
The historical arm name "active" denotes eligibility for gating. Check the
recorded alpha values for actual activation. The report found zero in both arms.
"""

from __future__ import annotations

import copy
import json
import statistics
from pathlib import Path

import icvl_core
import p1_calibrated_icvl_and_collapse_auroc as base
import torch
import torch.nn.functional as F

OUT_PATH = Path("results_p1_icvl_golden_active.json")


def run_golden_zone(seeds: tuple[int, ...] = (20, 21, 22, 23, 24)) -> dict:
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
    min_matches = 5  # ~36-50% golden zone -> strong positive/negative balance
    actor_steps = 30
    batch_prompts = 8

    eval_pass = {a: [] for a in arms}
    eval_bit = {a: [] for a in arms}
    cal_briers, cal_seps, cal_alphas = [], [], []
    k0_briers, k0_seps = [], []
    bad_briers, bad_seps, bad_alphas = [], [], []
    loc_hits = loc_total = 0

    def run_seed(seed: int):
        nonlocal loc_total, loc_hits
        data = base._make_reasoning_prompts(seed=seed, n_train=140, n_val=48, n_eval=64)
        tr_x, tr_y = data["train"]
        va_x, va_y = data["val"]
        ev_x, ev_y = data["eval"]

        torch.manual_seed(seed + 500)
        init_actor = base.ReasoningActor(p_dim=12, hidden=48, seq_len=seq_len)
        init_state = copy.deepcopy(init_actor.state_dict())

        def collect(xs, ys, s_seed):
            torch.manual_seed(s_seed)
            ox, oa, or_, ora, orr = [], [], [], [], []
            for i in range(len(xs)):
                acts, _ = init_actor.sample_group(xs[i], g_size)
                rews = base._reward_fn(acts, ys[i], min_matches=min_matches)
                ra, rr, _ = base._build_two_fold_tensors(acts, rews)
                ox.append(xs[i].unsqueeze(0).expand(g_size, -1))
                oa.append(acts)
                or_.append(rews)
                ora.append(ra)
                orr.append(rr)
            return torch.cat(ox, 0), torch.cat(oa, 0), torch.cat(or_, 0), torch.cat(ora, 0), torch.cat(orr, 0)

        tr_cx, tr_ca, tr_cr, tr_cra, tr_crr = collect(tr_x, tr_y, seed + 1000)
        va_cx, va_ca, va_cr, va_cra, va_crr = collect(va_x, va_y, seed + 2000)

        def train_crit(use_refs: bool, flip: bool = False, epochs: int = 35):
            torch.manual_seed(seed + (900 if use_refs else 800))
            crit = base.InContextValueCritic(p_dim=12, hidden=48, seq_len=seq_len)
            opt_c = torch.optim.AdamW(crit.parameters(), lr=5e-3)
            tgt = (1.0 - tr_cr) if flip else tr_cr
            for _ in range(epochs):
                perm = torch.randperm(len(tr_cx))
                for st in range(0, len(tr_cx), 128):
                    idx = perm[st : st + 128]
                    opt_c.zero_grad()
                    logits = crit.forward_values(tr_cx[idx], tr_ca[idx], tr_cra[idx], tr_crr[idx], use_refs=use_refs)
                    y_rep = tgt[idx].unsqueeze(-1).expand(-1, seq_len)
                    loss = F.binary_cross_entropy_with_logits(logits, y_rep)
                    loss.backward()
                    opt_c.step()
            with torch.no_grad():
                vp = torch.sigmoid(crit.forward_values(va_cx, va_ca, va_cra, va_crr, use_refs=use_refs))
                vy = va_cr.unsqueeze(-1).expand(-1, seq_len)
                brier = float(((vp - vy) ** 2).mean().item())
                v_pos = float(vp[va_cr >= 0.5].mean().item()) if (va_cr >= 0.5).any() else 0.5
                v_neg = float(vp[va_cr < 0.5].mean().item()) if (va_cr < 0.5).any() else 0.5
                sep = v_pos - v_neg
            return crit, brier, sep

        crit_cal, cb, cs = train_crit(True, False, 35)
        crit_k0, kb, ks = train_crit(False, False, 35)
        crit_bad, bb, bs = train_crit(True, True, 25)
        gate = icvl_core.CriticCalibrationGate(max_val_brier=0.22, min_value_separation=0.12, max_alpha=0.50)
        d_cal = gate.evaluate(val_brier=cb, val_separation=cs)
        d_bad = gate.evaluate(val_brier=bb, val_separation=bs)
        cal_briers.append(cb)
        cal_seps.append(cs)
        cal_alphas.append(d_cal.alpha)
        k0_briers.append(kb)
        k0_seps.append(ks)
        bad_briers.append(bb)
        bad_seps.append(bs)
        bad_alphas.append(d_bad.alpha)

        with torch.no_grad():
            for idx in range(len(va_x)):
                a_bad = va_y[idx].clone()
                t_err = 4
                a_bad[t_err] = 1 - a_bad[t_err]
                ra = va_cra[idx * g_size].unsqueeze(0)
                rr = va_crr[idx * g_size].unsqueeze(0)
                vb = torch.sigmoid(
                    crit_cal.forward_values(va_x[idx : idx + 1], a_bad.unsqueeze(0), ra, rr, use_refs=True)
                )[0].tolist()
                pred_t, _ = icvl_core.locate_counterfactual_error_step(vb)
                loc_total += 1
                if abs(pred_t - t_err) <= 1:
                    loc_hits += 1

        for arm in arms:
            actor = base.ReasoningActor(p_dim=12, hidden=48, seq_len=seq_len)
            actor.load_state_dict(init_state)
            opt_a = torch.optim.AdamW(actor.parameters(), lr=8e-3)
            for step in range(actor_steps):
                torch.manual_seed(seed * 1000 + step)
                p_idxs = torch.randperm(len(tr_x))[:batch_prompts]
                opt_a.zero_grad()
                aa, ao, ax, aadv = [], [], [], []
                for pi in p_idxs:
                    xp, yp = tr_x[pi], tr_y[pi]
                    acts, old_lps = actor.sample_group(xp, g_size)
                    rews = base._reward_fn(acts, yp, min_matches=min_matches)
                    rm, rs = float(rews.mean().item()), float(rews.std(unbiased=False).item())
                    if rs < 1e-6:
                        continue
                    if arm == "grpo":
                        sa = ((rews - rm) / (rs + 1e-6)).tolist()
                        ta = [[a] * seq_len for a in sa]
                    elif arm == "dr_grpo":
                        sa = (rews - rm).tolist()
                        ta = [[a] * seq_len for a in sa]
                    else:
                        sa = ((rews - rm) / (rs + 1e-6)).tolist()
                        ra, rr, _ = base._build_two_fold_tensors(acts, rews)
                        crit_u = (
                            crit_cal
                            if arm == "wetrain_icvl_active"
                            else (crit_k0 if arm == "icvl_uncond_k0" else crit_bad)
                        )
                        with torch.no_grad():
                            vs = torch.sigmoid(
                                crit_u.forward_values(
                                    xp.unsqueeze(0).expand(g_size, -1), acts, ra, rr, use_refs=(arm != "icvl_uncond_k0")
                                )
                            ).tolist()
                        icvl_tok = [
                            icvl_core.compute_token_level_gae(
                                vs[i], terminal_reward=float(rews[i].item()), gamma=1.0, lam=0.0
                            )
                            for i in range(g_size)
                        ]
                        alpha_u = (
                            d_cal.alpha
                            if arm == "wetrain_icvl_active"
                            else (d_bad.alpha if arm == "wetrain_corrupted_gated" else 0.50)
                        )
                        ta = icvl_core.compute_gated_hybrid_advantages(
                            grpo_seq_advantages=sa,
                            icvl_token_advantages=icvl_tok,
                            sampling_logprobs=old_lps.tolist(),
                            alpha=alpha_u,
                            surprisal_beta=0.25 if arm.startswith("wetrain") else 0.0,
                        )
                    aa.append(acts)
                    ao.append(old_lps)
                    ax.append(xp.unsqueeze(0).expand(g_size, -1))
                    aadv.extend(ta)
                if not aa:
                    continue
                logits = actor.forward_logits(torch.cat(ax, 0), torch.cat(aa, 0))
                cur_lp = F.log_softmax(logits, dim=-1).gather(-1, torch.cat(aa, 0).unsqueeze(-1)).squeeze(-1)
                ratio = torch.exp((cur_lp - torch.cat(ao, 0)).clamp(-10.0, 10.0))
                badv = torch.tensor(aadv, dtype=torch.float32)
                obj = torch.minimum(ratio * badv, torch.clamp(ratio, 0.8, 1.28) * badv)
                loss = -obj.mean() if arm != "dr_grpo" else -(obj.sum() / (obj.size(0) * seq_len))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
                opt_a.step()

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
                    m = int((torch.tensor(preds) == ev_y[i]).sum().item())
                    passes.append(1.0 if m >= min_matches else 0.0)
                    bits.append(m / seq_len)
            eval_pass[arm].append(statistics.mean(passes) * 100.0)
            eval_bit[arm].append(statistics.mean(bits) * 100.0)
        print(
            f"  [Golden seed={seed}] cal(B={cb:.3f},sep={cs:.3f},α={d_cal.alpha:.3f}) "
            f"bad(B={bb:.3f},sep={bs:.3f},α={d_bad.alpha:.3f}) | "
            f"GRPO={eval_pass['grpo'][-1]:.1f}% DrGRPO={eval_pass['dr_grpo'][-1]:.1f}% "
            f"k0={eval_pass['icvl_uncond_k0'][-1]:.1f}% Active={eval_pass['wetrain_icvl_active'][-1]:.1f}% "
            f"BadUng={eval_pass['icvl_corrupted_ungated'][-1]:.1f}% BadG={eval_pass['wetrain_corrupted_gated'][-1]:.1f}%",
            flush=True,
        )

    for seed in seeds:
        run_seed(seed)

    return {
        "min_matches": min_matches,
        "seeds": seeds,
        "critic_calibration": {
            "calibrated_2fold": {
                "val_brier_mean": round(statistics.mean(cal_briers), 4),
                "val_sep_mean": round(statistics.mean(cal_seps), 4),
                "alpha_mean": round(statistics.mean(cal_alphas), 4),
                "activated_seeds": sum(1 for a in cal_alphas if a > 0),
            },
            "uncond_k0": {
                "val_brier_mean": round(statistics.mean(k0_briers), 4),
                "val_sep_mean": round(statistics.mean(k0_seps), 4),
            },
            "corrupted_flipped": {
                "val_brier_mean": round(statistics.mean(bad_briers), 4),
                "val_sep_mean": round(statistics.mean(bad_seps), 4),
                "gated_alpha_mean": round(statistics.mean(bad_alphas), 4),
                "blocked_seeds": sum(1 for a in bad_alphas if a == 0.0),
            },
            "counterfactual_error_loc_pm1_acc_pct": round(loc_hits / max(loc_total, 1) * 100.0, 2),
        },
        "eval_pass_rate_pct": {
            a: {"mean": round(statistics.mean(v), 2), "std": round(statistics.stdev(v), 2)}
            for a, v in eval_pass.items()
        },
        "eval_bit_acc_pct": {
            a: {"mean": round(statistics.mean(v), 2), "std": round(statistics.stdev(v), 2)} for a, v in eval_bit.items()
        },
        "paired_active_vs": {
            b: base._paired_bootstrap_perm(eval_pass["wetrain_icvl_active"], eval_pass[b])
            for b in ("grpo", "dr_grpo", "icvl_uncond_k0", "icvl_corrupted_ungated")
        },
        "paired_bad_gated_vs_ungated": base._paired_bootstrap_perm(
            eval_pass["wetrain_corrupted_gated"], eval_pass["icvl_corrupted_ungated"]
        ),
    }


if __name__ == "__main__":
    res = run_golden_zone()
    OUT_PATH.write_text(json.dumps(res, indent=2))
    print(f"\nSaved -> {OUT_PATH}\n{json.dumps(res, indent=2)}")
