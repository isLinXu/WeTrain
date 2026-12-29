#!/usr/bin/env python3
"""P2 Local Audit Script: Standard Skip-Bad-Step Baseline (W4), Full Overhead Accounting (W5),
and Brier Skill Score Audit (W3).

Usage:
    See arxiv_repro/README.md for the launcher.
"""

from __future__ import annotations

import copy
import json
import statistics
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import p1_calibrated_icvl_and_collapse_auroc as icvlmod
import p1_real_fault_suite as f1mod
import torch
import torch.nn.functional as F
from torch import nn

from wetrain.governance import PreCommitGate, PreCommitGatePolicy

OUT_PATH = Path("results_p2_audit.json")


def run_f1_with_skip_baselines(trials: int = 5) -> dict[str, Any]:
    """Compare bare, grad_clip, skip_nonfinite, standard skip_loss_ratio, post_rollback, and WeTrain."""
    modes = (
        "bare",
        "grad_clip",
        "skip_nonfinite",
        "skip_loss_ratio",
        "post_rollback",
        "wetrain_pre_commit",
    )
    toxic_steps = {4, 8}
    lr = 2.5e-2
    kl_cap = 0.25
    loss_ratio_cap = 2.8
    out: dict[str, Any] = {}

    for scenario in ("moment_hijack", "kl_lr_spike"):
        metrics: dict[str, dict[str, list[float]]] = {
            m: {"eval_nll": [], "eval_acc": [], "max_applied_kl": [], "tpr": [], "fpr": []} for m in modes
        }
        for trial in range(trials):
            x_tr, y_tr, x_ev, y_ev = f1mod._make_policy_data(seed=1000 + trial)
            torch.manual_seed(2000 + trial)
            base_model = nn.Sequential(nn.Linear(16, 48), nn.Tanh(), nn.Linear(48, 8))
            init_state = copy.deepcopy(base_model.state_dict())

            for mode in modes:
                model = copy.deepcopy(base_model)
                model.load_state_dict(init_state)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.999))
                gate = PreCommitGate(
                    PreCommitGatePolicy(
                        max_kl=kl_cap,
                        kl_metric="kl",
                        max_loss_ratio=loss_ratio_cap if scenario == "moment_hijack" else None,
                        loss_metric="loss",
                        reject_non_finite=True,
                        rollback_after_consecutive_rejects=99,
                        anchor_interval_steps=1,
                    )
                )
                gate.record_anchor(step=0, path="anchor-0")
                loss_ema: float | None = None
                tp = fp = fn = tn = 0
                applied_kls: list[float] = []

                for step in range(1, 13):
                    with torch.no_grad():
                        logits_old = model(x_ev).clone()
                    opt.zero_grad(set_to_none=True)
                    is_toxic = step in toxic_steps
                    cur_lr = lr * 20.0 if (scenario == "kl_lr_spike" and is_toxic) else lr
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    logits_tr = model(x_tr)
                    if scenario == "moment_hijack" and is_toxic:
                        y_bad = torch.flip(y_tr, dims=[-1])
                        loss = (-(y_bad * F.log_softmax(logits_tr, dim=-1)).sum(dim=-1)).mean() * 25.0
                    else:
                        loss = (-(y_tr * F.log_softmax(logits_tr, dim=-1)).sum(dim=-1)).mean()
                    loss_val = float(loss.item())
                    loss.backward()
                    gn = f1mod._total_grad_norm(model)

                    if mode == "bare":
                        opt.step()
                        kl_app = f1mod._policy_kl(logits_old, model(x_ev))
                        fn += int(is_toxic)
                        tn += int(not is_toxic)
                    elif mode == "grad_clip":
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                        kl_app = f1mod._policy_kl(logits_old, model(x_ev))
                        fn += int(is_toxic)
                        tn += int(not is_toxic)
                    elif mode == "skip_nonfinite":
                        if not (torch.isfinite(torch.tensor(loss_val)) and torch.isfinite(torch.tensor(gn))):
                            opt.zero_grad(set_to_none=True)
                            kl_app = 0.0
                            tp += int(is_toxic)
                            fp += int(not is_toxic)
                        else:
                            opt.step()
                            kl_app = f1mod._policy_kl(logits_old, model(x_ev))
                            fn += int(is_toxic)
                            tn += int(not is_toxic)
                    elif mode == "skip_loss_ratio":
                        # Standard Megatron / PaLM / Llama-3 style loss-spike skip before opt.step()
                        trip = loss_ema is not None and loss_val > loss_ema * loss_ratio_cap
                        if trip:
                            opt.zero_grad(set_to_none=True)
                            kl_app = 0.0
                            tp += int(is_toxic)
                            fp += int(not is_toxic)
                        else:
                            loss_ema = loss_val if loss_ema is None else (0.8 * loss_ema + 0.2 * loss_val)
                            opt.step()
                            kl_app = f1mod._policy_kl(logits_old, model(x_ev))
                            fn += int(is_toxic)
                            tn += int(not is_toxic)
                    elif mode == "post_rollback":
                        th = copy.deepcopy(model.state_dict())
                        opt.step()
                        kl_post = f1mod._policy_kl(logits_old, model(x_ev))
                        ratio_trip = (
                            scenario == "moment_hijack"
                            and loss_ema is not None
                            and loss_val > loss_ema * loss_ratio_cap
                        )
                        if kl_post > kl_cap or ratio_trip:
                            model.load_state_dict(th)
                            kl_app = 0.0
                            tp += int(is_toxic)
                            fp += int(not is_toxic)
                        else:
                            loss_ema = loss_val if loss_ema is None else (0.8 * loss_ema + 0.2 * loss_val)
                            kl_app = kl_post
                            fn += int(is_toxic)
                            tn += int(not is_toxic)
                    else:
                        cand_kl = f1mod._preview_adamw_kl(model, opt, x_ev, logits_old)
                        dec = gate.evaluate(step=step, metrics={"kl": cand_kl, "loss": loss_val, "grad_norm": gn})
                        if dec.commit:
                            opt.step()
                            kl_app = f1mod._policy_kl(logits_old, model(x_ev))
                            fn += int(is_toxic)
                            tn += int(not is_toxic)
                        else:
                            opt.zero_grad(set_to_none=True)
                            kl_app = 0.0
                            tp += int(is_toxic)
                            fp += int(not is_toxic)
                    applied_kls.append(kl_app)

                nll, acc = f1mod._eval_policy(model, x_ev, y_ev)
                metrics[mode]["eval_nll"].append(nll)
                metrics[mode]["eval_acc"].append(acc * 100.0)
                metrics[mode]["max_applied_kl"].append(max(applied_kls))
                metrics[mode]["tpr"].append(tp / max(tp + fn, 1) * 100.0)
                metrics[mode]["fpr"].append(fp / max(fp + tn, 1) * 100.0)

        out[scenario] = {
            m: {k: {"mean": round(statistics.mean(v), 4), "std": round(statistics.stdev(v), 4)} for k, v in d.items()}
            for m, d in metrics.items()
        }
    return out


def measure_hidden_overhead() -> dict[str, Any]:
    """Measure real _preview_adamw_kl() latency AND real disk torch.save() anchor IO."""
    torch.manual_seed(0)
    # 1. Preview KL cost on F1 MLP
    model = nn.Sequential(nn.Linear(16, 48), nn.Tanh(), nn.Linear(48, 8))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(256, 16)
    y = torch.softmax(torch.randn(256, 8), dim=-1)
    loss = (-(y * F.log_softmax(model(x), dim=-1)).sum(dim=-1)).mean()
    loss.backward()
    opt.step()
    opt.zero_grad()
    loss = (-(y * F.log_softmax(model(x), dim=-1)).sum(dim=-1)).mean()
    loss.backward()
    with torch.no_grad():
        logits_old = model(x).clone()

    preview_ms = []
    for _ in range(50):
        t0 = perf_counter()
        _ = f1mod._preview_adamw_kl(model, opt, x, logits_old)
        preview_ms.append((perf_counter() - t0) * 1000.0)

    # 2. Pure PreCommitGate.evaluate latency
    gate = PreCommitGate(PreCommitGatePolicy(max_kl=0.25, max_loss_ratio=2.8))
    gate_ms = []
    for s in range(1, 501):
        t0 = perf_counter()
        gate.evaluate(step=s, metrics={"kl": 0.02, "loss": 1.0, "grad_norm": 0.5})
        gate_ms.append((perf_counter() - t0) * 1000.0)

    # 3. Real disk torch.save() Ping-Pong anchor IO (small MLP + 16 MB LoRA-rank8 proxy + 64 MB proxy)
    io_results = {}
    with tempfile.TemporaryDirectory() as tmp:
        for label, n_float32 in [
            ("f1_mlp_5KB", 1208),
            ("lora_r8_proxy_16MB", 4 * 1024 * 1024),
            ("lora_r8_35b_proxy_64MB", 16 * 1024 * 1024),
        ]:
            sd = {"w": torch.randn(n_float32, dtype=torch.float32)}
            path = Path(tmp) / f"{label}.pt"
            times = []
            for _ in range(5):
                t0 = perf_counter()
                torch.save(sd, path)
                times.append((perf_counter() - t0) * 1000.0)
            size_mb = path.stat().st_size / (1024 * 1024)
            io_results[label] = {
                "size_mb": round(size_mb, 3),
                "save_ms_mean": round(statistics.mean(times), 2),
                "save_ms_std": round(statistics.stdev(times), 2),
            }

    return {
        "pure_gate_ms_mean": round(statistics.mean(gate_ms), 4),
        "preview_adamw_kl_mlp_ms_mean": round(statistics.mean(preview_ms), 3),
        "preview_adamw_kl_mlp_ms_p95": round(sorted(preview_ms)[int(0.95 * len(preview_ms))], 3),
        "anchor_disk_io": io_results,
        "note": "In cloud LLM RLVR, full-weight 35B bf16 (~70 GB) per-step save is prohibitive; only LoRA adapter weights (~100-200 MB) or periodic anchors (K_anc >= 2) are checkpointed.",
    }


def compute_bss_audit() -> dict[str, Any]:
    """Compute exact held-out base rate p, constant-predictor B_ref=p(1-p), and BSS."""
    out = {}
    for label, min_m, seeds, n_val in [
        ("sparse_min6", 6, [10, 11, 12, 13, 14], 32),
        ("balanced_min5", 5, [20, 21, 22, 23, 24], 48),
    ]:
        p_vals = []
        b_refs = []
        for seed in seeds:
            data = icvlmod._make_reasoning_prompts(seed=seed, n_train=80, n_val=n_val, n_eval=64)
            va_x, va_y = data["val"]
            torch.manual_seed(seed + 500)
            actor = icvlmod.ReasoningActor(p_dim=12, hidden=48, seq_len=8)
            torch.manual_seed(seed + 2000)
            rs = []
            for i in range(len(va_x)):
                acts, _ = actor.sample_group(va_x[i], 8)
                rs.extend(icvlmod._reward_fn(acts, va_y[i], min_matches=min_m).tolist())
            p = statistics.mean(rs)
            p_vals.append(p)
            b_refs.append(p * (1.0 - p))
        b_ref_mean = statistics.mean(b_refs)
        p_mean = statistics.mean(p_vals)
        # Plug in observed B_val from saved P1 JSONs
        obs_b = 0.1305 if label == "sparse_min6" else 0.2758
        bss = 1.0 - obs_b / b_ref_mean
        out[label] = {
            "val_base_rate_p_mean": round(p_mean, 4),
            "constant_predictor_brier_ref": round(b_ref_mean, 4),
            "constant_passes_bmax_022": b_ref_mean <= 0.22,
            "observed_critic_brier": obs_b,
            "brier_skill_score_bss": round(bss, 4),
        }
    return out


def main() -> None:
    print("1/3 Running F1 with Megatron/Llama-3 skip-bad-step baseline...", flush=True)
    f1 = run_f1_with_skip_baselines(trials=5)
    print("2/3 Measuring hidden overhead (_preview_adamw_kl + anchor disk IO)...", flush=True)
    ov = measure_hidden_overhead()
    print("3/3 Auditing Brier Skill Score (BSS) against constant predictor...", flush=True)
    bss = compute_bss_audit()

    payload = {"f1_skip_baselines": f1, "hidden_overhead": ov, "bss_audit": bss}
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved -> {OUT_PATH}")
    print("\n=== F1 WITH SKIP BASELINES ===")
    for sc, body in f1.items():
        print(f"  -- {sc} --")
        for m, st in body.items():
            print(
                f"    {m:19s}: NLL={st['eval_nll']['mean']:.4f} | Acc={st['eval_acc']['mean']:.2f}% | MaxKL={st['max_applied_kl']['mean']:.4f} | TPR={st['tpr']['mean']:.0f}%"
            )
    print("\n=== HIDDEN OVERHEAD ===")
    print(json.dumps(ov, indent=2))
    print("\n=== BSS AUDIT ===")
    print(json.dumps(bss, indent=2))


if __name__ == "__main__":
    main()
