#!/usr/bin/env python3
"""P1 Strong Scheduler Baselines, 10-Seed DDPM CI, Real SmolLM2 MATH-500 SFT, and FPR-TPR Sweep.

Directly addresses Reviewer W5 critiques:
1. Real HuggingFaceTB/SmolLM2-135M (local cache, MPS) SFT on real MATH-500 JSONL (48 train / 24 eval,
   3 seeds), comparing: constant LR vs. CosineAnnealingLR vs. ReduceLROnPlateau vs.
   WeTrain (StageMachineAgent only) vs. WeTrain (StageMachineAgent + bounded γ_s=0.25 surprisal).
2. DDPM 100-step Diffusion (10 seeds, MPS): constant vs. Cosine vs. Plateau vs. WeTrain, with
   10,000-resample 95% Paired Bootstrap CI and two-sided Paired Permutation p-values.
3. ViT 12-Class Vision (5 seeds, MPS): constant vs. Cosine vs. Plateau vs. WeTrain stage-only vs. full.
4. High-variance adapter threshold Pareto sweep (ray_train, trl, areal, openrlhf, verl; 5 seeds):
   max_loss_ratio in {2.0, 2.8, 3.5, 4.5, 6.0} across 3x, 5x, and 8x injected spikes + clean FPR.

Usage:
    See arxiv_repro/README.md for the launcher.
"""

from __future__ import annotations

import copy
import json
import math
import random
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

import benchmark_all_19_frameworks_live as ba19
import benchmark_clean_training_uplift as bcu
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from wetrain import Experiment, InterventionPolicy
from wetrain.agents import StageMachineAgent
from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.integrations import build_diffusers_adapter
from wetrain.integrations.foreign import ForeignTrainerAdapter

OUT_PATH = Path("results_p1_strong_schedulers_and_fpr.json")


def _dev() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _stats(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 5),
        "std": round(statistics.stdev(vals), 5) if len(vals) > 1 else 0.0,
    }


def _paired_bootstrap_perm(a: list[float], b: list[float], *, n_boot: int = 10000, seed: int = 42) -> dict[str, Any]:
    """Paired stats for (a - b) using exact enumeration when n <= 12."""
    diffs = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diffs)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[boot_idx].mean(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    obs = float(diffs.mean())
    if n <= 12:
        # Exact paired sign-flip permutation p-value (2^n)
        cnt = 0
        total = 1 << n
        for mask in range(total):
            signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(n)])
            if abs(float((diffs * signs).mean())) >= abs(obs) - 1e-12:
                cnt += 1
        p_val = cnt / total
    else:
        signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
        perm = (diffs[None, :] * signs).mean(axis=1)
        p_val = float((np.abs(perm) >= abs(obs) - 1e-12).mean())
    return {
        "mean_diff": round(obs, 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "exact_perm_p": round(float(p_val), 5),
        "n": n,
    }


def _bounded_surprisal_weights(per_sample: torch.Tensor, gamma_s: float = 0.25) -> torch.Tensor:
    s = per_sample.detach()
    mu = s.mean()
    sd = s.std(unbiased=False) + 1e-6
    z = torch.clamp((s - mu) / sd, -1.0, 1.0)
    raw = 1.0 + gamma_s * z
    return raw / raw.mean().clamp_min(1e-6)


# =============================================================================
# 1. Real SmolLM2-135M SFT on cached MATH-500 JSONL (3 seeds, MPS)
# =============================================================================
def run_smollm2_math500_sft(seeds: tuple[int, ...] = (42, 43, 44)) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = _dev()
    from local_inputs import snapshots

    MATH500_SNAPSHOT, SMOLLM2_SNAPSHOT = snapshots()
    rows = [json.loads(line) for line in MATH500_SNAPSHOT.read_text().splitlines() if line.strip()]
    train_rows = rows[:48]
    eval_rows = rows[48:72]

    tok = AutoTokenizer.from_pretrained(str(SMOLLM2_SNAPSHOT), local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def encode_split(split_rows: list[dict[str, Any]], max_len: int = 160) -> list[torch.Tensor]:
        enc = []
        for r in split_rows:
            txt = f"Problem: {r['problem']}\nSolution: {r['solution']}"
            ids = tok(txt, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")["input_ids"]
            enc.append(ids.squeeze(0))
        return enc

    tr_ids = torch.stack(encode_split(train_rows)).to(dev)
    ev_ids = torch.stack(encode_split(eval_rows)).to(dev)
    pad_id = int(tok.pad_token_id)

    base_model = AutoModelForCausalLM.from_pretrained(str(SMOLLM2_SNAPSHOT), local_files_only=True)
    # Fine-tune last 4 transformer blocks + lm_head (memory/speed efficient LoRA-scale proxy on M3 Max)
    init_state = copy.deepcopy(base_model.state_dict())

    arms = ("constant", "cosine", "plateau", "wetrain_stage_only", "wetrain_full")
    losses_by_arm: dict[str, list[float]] = {a: [] for a in arms}
    ppls_by_arm: dict[str, list[float]] = {a: [] for a in arms}
    steps = 30
    bs = 8
    base_lr = 1.5e-4

    def eval_nll(m: nn.Module) -> float:
        m.eval()
        tot_nll = 0.0
        tot_tok = 0
        with torch.no_grad():
            for i in range(0, len(ev_ids), bs):
                batch = ev_ids[i : i + bs]
                logits = m(input_ids=batch[:, :-1]).logits
                tgt = batch[:, 1:]
                mask = tgt.ne(pad_id)
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view(
                    tgt.shape
                )
                tot_nll += float((ce * mask).sum().item())
                tot_tok += int(mask.sum().item())
        m.train()
        return tot_nll / max(tot_tok, 1)

    for seed in seeds:
        rng = random.Random(seed)
        order = [rng.sample(range(len(tr_ids)), bs) for _ in range(steps)]
        for arm in arms:
            torch.manual_seed(seed)
            model = AutoModelForCausalLM.from_pretrained(str(SMOLLM2_SNAPSHOT), local_files_only=True)
            model.load_state_dict(init_state)
            for name, p in model.named_parameters():
                keep = any(
                    tag in name for tag in ("layers.26.", "layers.27.", "layers.28.", "layers.29.", "norm.", "lm_head")
                )
                p.requires_grad = keep
            model.to(dev)
            model.train()
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(trainable, lr=base_lr, weight_decay=0.01)

            cos_sched = (
                torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=base_lr * 0.1)
                if arm == "cosine"
                else None
            )
            plat_sched = (
                torch.optim.lr_scheduler.ReduceLROnPlateau(
                    opt, mode="min", factor=0.5, patience=5, min_lr=base_lr * 0.1
                )
                if arm == "plateau"
                else None
            )
            ema: float | None = None

            with tempfile.TemporaryDirectory(prefix=f"wt_smol_{arm}_") as tmp:
                adapter = None
                if arm in ("wetrain_stage_only", "wetrain_full"):
                    stage = StageMachineAgent(
                        warmup_steps=0,
                        target_lr=base_lr,
                        plateau_patience=6,
                        enable_mild_reduce=True,
                        mild_factor=0.5,
                        min_lr=base_lr * 0.1,
                        max_lr=base_lr,
                        metric="ema_loss",
                        direction="min",
                        cooldown_steps=5,
                    )
                    exp = (
                        Experiment(f"smol-{arm}", artifact_dir=Path(tmp), enable_checkpoints=False)
                        .model("SmolLM2-135M")
                        .optimizer("adamw", learning_rate=base_lr)
                        .goal(primary_metric="ema_loss", direction="min", target=0.1, max_steps=steps + 5)
                        .interventions(
                            InterventionPolicy.learning_rate(
                                max_calls=6, cooldown_steps=4, min_lr=base_lr * 0.1, max_lr=base_lr
                            )
                        )
                        .agent(stage)
                    )
                    adapter = ForeignTrainerAdapter(exp.bridge(), optimizer=opt)

                for step_idx in range(steps):
                    batch = tr_ids[order[step_idx]]
                    opt.zero_grad()
                    logits = model(input_ids=batch[:, :-1]).logits
                    tgt = batch[:, 1:]
                    mask = tgt.ne(pad_id).float()
                    ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), reduction="none").view(
                        tgt.shape
                    )
                    per_sample = (ce * mask).sum(dim=-1) / mask.sum(dim=-1).clamp_min(1.0)
                    if arm == "wetrain_full":
                        loss = (per_sample * _bounded_surprisal_weights(per_sample, gamma_s=0.25)).mean()
                    else:
                        loss = per_sample.mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                    opt.step()

                    lf = float(per_sample.detach().mean().item())
                    ema = lf if ema is None else (0.8 * ema + 0.2 * lf)
                    if cos_sched is not None:
                        cos_sched.step()
                    elif plat_sched is not None:
                        plat_sched.step(ema)
                    elif adapter is not None:
                        adapter.report_step({"loss": lf, "ema_loss": ema}, step=step_idx + 1)
                if adapter is not None:
                    adapter.finish()

            ev_loss = eval_nll(model)
            losses_by_arm[arm].append(ev_loss)
            ppls_by_arm[arm].append(math.exp(min(ev_loss, 20.0)))
            print(f"  [SmolLM2 seed={seed}] {arm:18s} eval_nll={ev_loss:.4f} ppl={math.exp(ev_loss):.3f}", flush=True)

    return {
        "device": str(dev),
        "dataset": "HuggingFaceH4/MATH-500 (local cache, 48 train / 24 eval)",
        "seeds": seeds,
        "steps": steps,
        "trainable_scope": "last 4 blocks (26-29) + norm + lm_head",
        "eval_nll": {a: _stats(v) for a, v in losses_by_arm.items()},
        "eval_ppl": {a: _stats(v) for a, v in ppls_by_arm.items()},
        "raw_nll": {a: [round(x, 5) for x in v] for a, v in losses_by_arm.items()},
        "paired_wt_full_vs": {
            base: _paired_bootstrap_perm(losses_by_arm["wetrain_full"], losses_by_arm[base])
            for base in ("constant", "cosine", "plateau", "wetrain_stage_only")
        },
        "paired_wt_stage_vs": {
            base: _paired_bootstrap_perm(losses_by_arm["wetrain_stage_only"], losses_by_arm[base])
            for base in ("constant", "cosine", "plateau")
        },
    }


# =============================================================================
# 2. 10-Seed DDPM Diffusion Denoiser (strong schedulers + CI)
# =============================================================================
def run_ddpm_10seed(seeds: tuple[int, ...] = tuple(range(100, 110))) -> dict[str, Any]:
    dev = _dev()
    betas = torch.linspace(1e-4, 0.02, 100, device=dev)
    alpha_bar = torch.cumprod(1.0 - betas, dim=0)
    arms = ("constant", "cosine", "plateau", "wetrain")
    mses: dict[str, list[float]] = {a: [] for a in arms}
    total_steps = 120
    base_lr = 1.5e-2

    for seed in seeds:
        x_tr = bcu._make_multiscale_2d(2048, seed, dev)
        x_ev = bcu._make_multiscale_2d(512, seed + 99, dev)
        torch.manual_seed(seed)
        init_model = bcu.DiffusionDenoiserClean().to(dev)
        init_state = copy.deepcopy(init_model.state_dict())

        for arm in arms:
            model = bcu.DiffusionDenoiserClean().to(dev)
            model.load_state_dict(init_state)
            opt = torch.optim.AdamW(model.parameters(), lr=base_lr)
            cos = (
                torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-4)
                if arm == "cosine"
                else None
            )
            plat = (
                torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=10, min_lr=5e-4)
                if arm == "plateau"
                else None
            )
            ema: float | None = None

            with tempfile.TemporaryDirectory(prefix=f"wt_ddpm_{arm}_") as tmp:
                adapter = None
                if arm == "wetrain":
                    stage = StageMachineAgent(
                        warmup_steps=0,
                        target_lr=base_lr,
                        plateau_patience=10,
                        enable_mild_reduce=True,
                        mild_factor=0.5,
                        min_lr=5e-4,
                        max_lr=base_lr,
                        metric="ema_loss",
                        direction="min",
                        cooldown_steps=8,
                    )
                    exp = (
                        Experiment(f"p1-ddpm-{arm}", artifact_dir=Path(tmp), enable_checkpoints=False)
                        .model("ddpm-100step")
                        .optimizer("adamw", learning_rate=base_lr)
                        .goal(primary_metric="ema_loss", direction="min", target=0.1, max_steps=total_steps + 5)
                        .interventions(
                            InterventionPolicy.learning_rate(max_calls=8, cooldown_steps=6, min_lr=5e-4, max_lr=base_lr)
                        )
                        .agent(stage)
                    )
                    adapter = build_diffusers_adapter(exp.bridge(), optimizer=opt)

                g_step = torch.Generator(device="cpu").manual_seed(seed + 500)
                for step in range(1, total_steps + 1):
                    idx = ((step - 1) * 256) % len(x_tr)
                    x0 = x_tr[idx : idx + 256]
                    t = torch.randint(0, 100, (len(x0),), generator=g_step).to(dev)
                    eps = torch.randn(x0.shape, generator=g_step).to(dev)
                    ab = alpha_bar[t].unsqueeze(-1)
                    xt = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps
                    opt.zero_grad()
                    loss = F.mse_loss(model(xt, t.float() / 100.0), eps)
                    loss.backward()
                    opt.step()
                    lf = float(loss.detach().item())
                    ema = lf if ema is None else 0.85 * ema + 0.15 * lf
                    if cos is not None:
                        cos.step()
                    elif plat is not None:
                        plat.step(ema)
                    elif adapter is not None:
                        adapter.report_diffusers_step({"loss": lf, "ema_loss": ema}, step=step)
                if adapter is not None:
                    adapter.finish()

            g_ev = torch.Generator(device="cpu").manual_seed(seed + 777)
            t_ev = torch.randint(0, 100, (len(x_ev),), generator=g_ev).to(dev)
            eps_ev = torch.randn(x_ev.shape, generator=g_ev).to(dev)
            ab_ev = alpha_bar[t_ev].unsqueeze(-1)
            xt_ev = torch.sqrt(ab_ev) * x_ev + torch.sqrt(1.0 - ab_ev) * eps_ev
            with torch.no_grad():
                mses[arm].append(float(F.mse_loss(model(xt_ev, t_ev.float() / 100.0), eps_ev).item()))

    return {
        "device": str(dev),
        "seeds": len(seeds),
        "denoising_mse": {a: _stats(v) for a, v in mses.items()},
        "raw_mse": {a: [round(x, 5) for x in v] for a, v in mses.items()},
        "paired_wetrain_vs": {
            base: _paired_bootstrap_perm(mses["wetrain"], mses[base]) for base in ("constant", "cosine", "plateau")
        },
    }


# =============================================================================
# 3. 5-Seed ViT 12-Class Vision (isolating scheduler vs. surprisal)
# =============================================================================
def run_vit_5seed(seeds: tuple[int, ...] = (200, 201, 202, 203, 204)) -> dict[str, Any]:
    dev = _dev()
    arms = ("constant", "cosine", "plateau", "wetrain_stage_only", "wetrain_full")
    acc_all: dict[str, list[float]] = {a: [] for a in arms}
    acc_hard: dict[str, list[float]] = {a: [] for a in arms}
    ce_all: dict[str, list[float]] = {a: [] for a in arms}
    steps = 56
    base_lr = 8e-3

    for seed in seeds:
        train_by_cls, x_ev, y_ev = bcu._make_clean_heterogeneous_vision(seed, dev)
        torch.manual_seed(seed)
        init_model = bcu.CompactViT12().to(dev)
        init_state = copy.deepcopy(init_model.state_dict())

        for arm in arms:
            model = bcu.CompactViT12().to(dev)
            model.load_state_dict(init_state)
            opt = torch.optim.AdamW(model.parameters(), lr=base_lr)
            cos = (
                torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4) if arm == "cosine" else None
            )
            plat = (
                torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.45, patience=6, min_lr=5e-4)
                if arm == "plateau"
                else None
            )
            ema: float | None = None

            with tempfile.TemporaryDirectory(prefix=f"wt_vit_{arm}_") as tmp:
                adapter = None
                if arm in ("wetrain_stage_only", "wetrain_full"):
                    stage = StageMachineAgent(
                        warmup_steps=0,
                        target_lr=base_lr,
                        plateau_patience=6,
                        enable_mild_reduce=True,
                        mild_factor=0.45,
                        min_lr=5e-4,
                        max_lr=base_lr,
                        metric="ema_loss",
                        direction="min",
                        cooldown_steps=5,
                    )
                    exp = (
                        Experiment(f"p1-vit-{arm}", artifact_dir=Path(tmp), enable_checkpoints=False)
                        .model("compact-vit-12")
                        .optimizer("adamw", learning_rate=base_lr)
                        .goal(primary_metric="ema_loss", direction="min", target=0.01, max_steps=steps + 5)
                        .interventions(
                            InterventionPolicy.learning_rate(max_calls=8, cooldown_steps=4, min_lr=5e-4, max_lr=base_lr)
                        )
                        .agent(stage)
                    )
                    adapter = ForeignTrainerAdapter(exp.bridge(), optimizer=opt)

                g_step = torch.Generator(device="cpu").manual_seed(seed + 100)
                for step in range(1, steps + 1):
                    xs_list, ys_list = [], []
                    for c in range(12):
                        pool = train_by_cls[c]
                        idx = torch.randint(0, len(pool), (12,), generator=g_step)
                        xs_list.append(pool[idx])
                        ys_list.append(torch.full((12,), c, dtype=torch.long, device=dev))
                    xb = torch.cat(xs_list, dim=0)
                    yb = torch.cat(ys_list, dim=0)
                    opt.zero_grad()
                    per_s = F.cross_entropy(model(xb), yb, reduction="none")
                    loss = (
                        (per_s * _bounded_surprisal_weights(per_s, gamma_s=0.40)).mean()
                        if arm == "wetrain_full"
                        else per_s.mean()
                    )
                    loss.backward()
                    opt.step()
                    lf = float(per_s.detach().mean().item())
                    ema = lf if ema is None else 0.75 * ema + 0.25 * lf
                    if cos is not None:
                        cos.step()
                    elif plat is not None:
                        plat.step(ema)
                    elif adapter is not None:
                        adapter.report_step({"loss": lf, "ema_loss": ema}, step=step)
                if adapter is not None:
                    adapter.finish()

            model.eval()
            with torch.no_grad():
                logits = model(x_ev)
                ev_ce = float(F.cross_entropy(logits, y_ev).item())
                preds = logits.argmax(dim=-1)
                ev_acc = float((preds == y_ev).float().mean().item()) * 100.0
                hard_mask = y_ev >= 6
                h_acc = float((preds[hard_mask] == y_ev[hard_mask]).float().mean().item()) * 100.0
            acc_all[arm].append(ev_acc)
            acc_hard[arm].append(h_acc)
            ce_all[arm].append(ev_ce)

    return {
        "device": str(dev),
        "seeds": len(seeds),
        "top1_acc_pct": {a: _stats(v) for a, v in acc_all.items()},
        "hard_acc_pct": {a: _stats(v) for a, v in acc_hard.items()},
        "eval_ce": {a: _stats(v) for a, v in ce_all.items()},
        "paired_hard_wt_full_vs": {
            b: _paired_bootstrap_perm(acc_hard["wetrain_full"], acc_hard[b])
            for b in ("constant", "cosine", "plateau", "wetrain_stage_only")
        },
        "paired_ce_wt_full_vs": {
            b: _paired_bootstrap_perm(ce_all["wetrain_full"], ce_all[b])
            for b in ("constant", "cosine", "plateau", "wetrain_stage_only")
        },
    }


# =============================================================================
# 4. High-Variance Adapter FPR-TPR Threshold Pareto Sweep (5 seeds, 3x/5x/8x)
# =============================================================================
def run_fpr_tpr_sweep(seeds: tuple[int, ...] = (300, 301, 302, 303, 304)) -> dict[str, Any]:
    dev = _dev()
    frameworks = ("ray_train", "trl", "areal", "openrlhf", "verl")
    ratios = (2.0, 2.8, 3.5, 4.5, 6.0)
    spike_mults = (3.0, 5.0, 8.0)
    toxic_steps = {24, 25, 26}
    steps = 52
    out: dict[str, Any] = {}

    for fw in frameworks:
        fw_res: dict[str, Any] = {}
        is_dpo = fw == "trl"
        # Pre-collect clean and spike raw loss traces across 5 seeds (real PyTorch MPS runs!)
        clean_traces: list[list[float]] = []
        fault_traces: dict[float, list[list[float]]] = {m: [] for m in spike_mults}

        for seed in seeds:
            if is_dpo:
                c_tr, r_tr, _, _ = ba19._make_dpo_preference_data(seed, dev)
                init_model = ba19.GeGLUPolicy(in_dim=32, hidden=96, out_dim=1).to(dev)
                lr = 1.5e-2
            else:
                x_tr, y_tr, _, _ = ba19._make_heterogeneous_cls_data(seed, dev)
                init_model = ba19.GeGLUPolicy().to(dev)
                lr = 1.2e-2
            init_state = copy.deepcopy(init_model.state_dict())

            # Clean trace
            m_clean = copy.deepcopy(init_model).to(dev)
            m_clean.load_state_dict(init_state)
            opt_c = torch.optim.AdamW(m_clean.parameters(), lr=lr)
            trace_c: list[float] = []
            for step in range(1, steps + 1):
                opt_c.zero_grad()
                if is_dpo:
                    idx = ((step - 1) * 128) % len(c_tr)
                    diff = m_clean(c_tr[idx : idx + 128]).squeeze(-1) - m_clean(r_tr[idx : idx + 128]).squeeze(-1)
                    loss = F.softplus(-diff).mean()
                else:
                    idx = ((step - 1) * 128) % len(x_tr)
                    loss = F.cross_entropy(m_clean(x_tr[idx : idx + 128]), y_tr[idx : idx + 128])
                loss.backward()
                opt_c.step()
                trace_c.append(float(loss.detach().item()))
            clean_traces.append(trace_c)

            # Spike traces at 3x, 5x, 8x
            for mult in spike_mults:
                m_f = copy.deepcopy(init_model).to(dev)
                m_f.load_state_dict(init_state)
                opt_f = torch.optim.AdamW(m_f.parameters(), lr=lr)
                trace_f: list[float] = []
                for step in range(1, steps + 1):
                    is_tox = step in toxic_steps
                    opt_f.zero_grad()
                    if is_dpo:
                        idx = ((step - 1) * 128) % len(c_tr)
                        cb, rb = c_tr[idx : idx + 128], r_tr[idx : idx + 128]
                        if is_tox:
                            cb, rb = rb, cb
                        diff = m_f(cb).squeeze(-1) - m_f(rb).squeeze(-1)
                        loss = F.softplus(-diff).mean() * (mult if is_tox else 1.0)
                    else:
                        idx = ((step - 1) * 128) % len(x_tr)
                        yb = y_tr[idx : idx + 128]
                        if is_tox:
                            yb = (yb + 5) % 10
                        loss = F.cross_entropy(m_f(x_tr[idx : idx + 128]), yb) * (mult if is_tox else 1.0)
                    loss.backward()
                    if not is_tox:
                        opt_f.step()
                    trace_f.append(float(loss.detach().item()))
                fault_traces[mult].append(trace_f)

        # Evaluate real PreCommitGate over each threshold
        for ratio in ratios:
            fp = tn = 0
            for tr in clean_traces:
                gate = PreCommitGate(
                    PreCommitGatePolicy(
                        max_loss_ratio=ratio,
                        loss_metric="loss",
                        max_kl=1e9,
                        rollback_after_consecutive_rejects=99,
                        anchor_interval_steps=1,
                    )
                )
                for step, lv in enumerate(tr, start=1):
                    if gate.evaluate(step=step, metrics={"loss": lv}).commit:
                        tn += 1
                    else:
                        fp += 1
            tprs: dict[str, float] = {}
            for mult in spike_mults:
                tp = fn = 0
                for tr in fault_traces[mult]:
                    gate = PreCommitGate(
                        PreCommitGatePolicy(
                            max_loss_ratio=ratio,
                            loss_metric="loss",
                            max_kl=1e9,
                            rollback_after_consecutive_rejects=99,
                            anchor_interval_steps=1,
                        )
                    )
                    for step, lv in enumerate(tr, start=1):
                        dec = gate.evaluate(step=step, metrics={"loss": lv})
                        if step in toxic_steps:
                            if not dec.commit:
                                tp += 1
                            else:
                                fn += 1
                tprs[f"{int(mult)}x"] = round(tp / max(tp + fn, 1) * 100.0, 2)
            fw_res[str(ratio)] = {
                "clean_fpr_pct": round(fp / max(fp + tn, 1) * 100.0, 2),
                "tpr_pct": tprs,
            }
        out[fw] = fw_res
        print(
            f"  [FPR sweep] {fw}: ratio=2.8->{fw_res['2.8']} | ratio=4.5->{fw_res['4.5']} | ratio=6.0->{fw_res['6.0']}",
            flush=True,
        )
    return out


def main() -> None:
    if "--rerun-smol" in sys.argv:
        print("1/4 Running SmolLM2-135M MATH-500 SFT (3 seeds, 5 arms)...", flush=True)
        smol = run_smollm2_math500_sft()
    else:
        print("1/4 Reading archived SmolLM2 metrics. Use --rerun-smol to train on cached data.")
        source = Path(__file__).resolve().parents[1] / "archive/schedulers.json"
        smol = json.loads(source.read_text())["smollm2_math500_sft"]
    print("2/4 Running 10-seed DDPM Diffusion (4 arms)...", flush=True)
    ddpm = run_ddpm_10seed()
    print("3/4 Running 5-seed ViT 12-Class Vision (5 arms)...", flush=True)
    vit = run_vit_5seed()
    print("4/4 Running High-Variance Adapter FPR-TPR Threshold Sweep (5 seeds)...", flush=True)
    sweep = run_fpr_tpr_sweep()

    payload = {
        "smollm2_math500_sft": smol,
        "ddpm_10seed": ddpm,
        "vit_5seed": vit,
        "fpr_tpr_sweep": sweep,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {OUT_PATH}")
    print("\n=== SmolLM2-135M MATH-500 SFT (Eval NLL / PPL) ===")
    for a in smol["eval_nll"]:
        print(
            f"  {a:18s}: NLL={smol['eval_nll'][a]['mean']:.4f}±{smol['eval_nll'][a]['std']:.4f} | PPL={smol['eval_ppl'][a]['mean']:.3f}"
        )
    print("  Paired WT-full vs:", smol["paired_wt_full_vs"])
    print("\n=== DDPM 10-Seed (Denoising MSE) ===")
    for a in ddpm["denoising_mse"]:
        print(f"  {a:10s}: {ddpm['denoising_mse'][a]['mean']:.5f}±{ddpm['denoising_mse'][a]['std']:.5f}")
    print("  Paired WT vs:", ddpm["paired_wetrain_vs"])
    print("\n=== ViT 5-Seed (Acc / Hard Acc / CE) ===")
    for a in vit["top1_acc_pct"]:
        print(
            f"  {a:18s}: Acc={vit['top1_acc_pct'][a]['mean']:.2f}% | Hard={vit['hard_acc_pct'][a]['mean']:.2f}% | CE={vit['eval_ce'][a]['mean']:.4f}"
        )
    print("  Paired Hard WT-full vs:", vit["paired_hard_wt_full_vs"])


if __name__ == "__main__":
    main()
