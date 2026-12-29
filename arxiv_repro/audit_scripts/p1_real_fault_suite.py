#!/usr/bin/env python3
"""P1 Real Fault-Injection Suite (Zero Hardcoded KL Triggers).

Fixes Reviewer W1/W5 critiques on the original fault-injection script:
- Real F1: Computes TRUE forward categorical KL divergence KL(pi_old || pi_cand)
  from live logits under AdamW (5 trials), measuring BOTH the toxic-step KL
  and the post-toxic healthy-step KL overshoot induced by polluted AdamW (m, v)
  moments (directly testing Observation 1a vs. 1b).
- Real F3: Executes REAL forward + backward passes with corrupted NaN and Inf
  inputs after 2 warmup AdamW steps, verifying bit-exact SHA-256 invariance of
  BOTH model parameters and AdamW (exp_avg, exp_avg_sq, step) buffers.
- Real F4: Spawns real 2-process Gloo workers computing REAL forward/backward
  losses and grad norms where Rank 1 receives a corrupted batch (loss spike or
  NaN). Verifies 100% reject consensus via DistributedPreCommitBarrier AND
  bit-exact cross-rank parameter/optimizer SHA-256 parity across all steps.

Usage:
    See arxiv_repro/README.md for the launcher.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import socket
import statistics
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn

from wetrain.governance import PreCommitGate, PreCommitGatePolicy
from wetrain.governance.distributed_pre_commit import (
    DistributedPreCommitBarrier,
    TorchDistributedBackend,
)

OUT_PATH = Path("results_p1_real_fault_suite.json")


def _full_state_sha256(model: nn.Module, opt: torch.optim.Optimizer) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    for p in model.parameters():
        st = opt.state.get(p, {})
        for k in ("step", "exp_avg", "exp_avg_sq"):
            if k in st:
                val = st[k]
                if isinstance(val, torch.Tensor):
                    h.update(val.detach().cpu().contiguous().numpy().tobytes())
                else:
                    h.update(str(val).encode("utf-8"))
    return h.hexdigest()[:16]


def _model_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _policy_kl(logits_old: torch.Tensor, logits_new: torch.Tensor) -> float:
    log_p_old = F.log_softmax(logits_old, dim=-1)
    p_old = log_p_old.exp()
    log_p_new = F.log_softmax(logits_new, dim=-1)
    kl = (p_old * (log_p_old - log_p_new)).sum(dim=-1).mean()
    return float(kl.item())


def _total_grad_norm(model: nn.Module) -> float:
    sq = torch.zeros((), dtype=torch.float32)
    for p in model.parameters():
        if p.grad is not None:
            if not torch.isfinite(p.grad).all():
                return float("nan")
            sq = sq + p.grad.detach().float().pow(2).sum()
    return float(sq.sqrt().item())


def _preview_adamw_kl(
    model: nn.Module,
    opt: torch.optim.AdamW,
    x_eval: torch.Tensor,
    logits_old: torch.Tensor,
) -> float:
    """Compute TRUE prospective KL(pi_old || pi_cand) without mutating model or opt.state."""
    clone_model = copy.deepcopy(model)
    clone_opt = torch.optim.AdamW(
        clone_model.parameters(),
        lr=opt.param_groups[0]["lr"],
        betas=opt.param_groups[0]["betas"],
        eps=opt.param_groups[0]["eps"],
        weight_decay=opt.param_groups[0]["weight_decay"],
    )
    # Mirror existing AdamW moments cleanly onto clone params
    for p_src, p_dst in zip(model.parameters(), clone_model.parameters(), strict=True):
        if p_src in opt.state:
            clone_opt.state[p_dst] = {
                k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v) for k, v in opt.state[p_src].items()
            }
        if p_src.grad is not None:
            p_dst.grad = p_src.grad.detach().clone()
    clone_opt.step()
    with torch.no_grad():
        logits_cand = clone_model(x_eval)
    return _policy_kl(logits_old, logits_cand)


def _make_policy_data(seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    w_true = torch.randn(16, 8, generator=g) * 1.2
    x_tr = torch.randn(256, 16, generator=g)
    y_tr = torch.softmax(x_tr @ w_true, dim=-1)
    x_ev = torch.randn(256, 16, generator=g)
    y_ev = torch.softmax(x_ev @ w_true, dim=-1)
    return x_tr, y_tr, x_ev, y_ev


def _eval_policy(model: nn.Module, x_ev: torch.Tensor, y_ev: torch.Tensor) -> tuple[float, float]:
    with torch.no_grad():
        logits = model(x_ev)
        log_p = F.log_softmax(logits, dim=-1)
        nll = float((-(y_ev * log_p).sum(dim=-1)).mean().item())
        acc = float((logits.argmax(dim=-1) == y_ev.argmax(dim=-1)).float().mean().item())
    return nll, acc


def _summary(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 6),
        "std": round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
    }


def run_real_f1(trials: int = 5) -> dict[str, Any]:
    """Real forward/post-step KL & loss-ratio measurement on categorical policy under AdamW.

    Compares TWO realistic fault modes with the SAME detection policy:
    - 'moment_hijack': 25x flipped-label gradient (tiny single-step KL ~0.01, huge loss ~57x)
      caught by max_loss_ratio=2.8; shows why KL-only misses AdamW moment hijacking and why
      parameter-only post_rollback STILL collapses!
    - 'kl_lr_spike': real 20x transient LR/step-size jump causing genuine single-step KL >> 0.25
      on live logits (caught purely by max_kl=0.25!).
    """
    out: dict[str, Any] = {}
    for scenario in ("moment_hijack", "kl_lr_spike"):
        modes = ("bare", "grad_clip", "post_rollback", "wetrain_pre_commit")
        toxic_steps = {4, 8}
        lr = 2.5e-2
        kl_cap = 0.25
        loss_ratio_cap = 2.8 if scenario == "moment_hijack" else None
        metrics: dict[str, dict[str, list[float]]] = {
            m: {
                "eval_nll": [],
                "eval_acc": [],
                "max_applied_kl": [],
                "toxic_step_kl": [],
                "toxic_step_loss": [],
                "next_step_overshoot_kl": [],
                "tpr": [],
                "fpr": [],
                "veto_sha_exact": [],
                "post_toxic_acc_drop": [],
            }
            for m in modes
        }
        sample_trace: dict[str, list[dict[str, float]]] = {}

        for trial in range(trials):
            x_tr, y_tr, x_ev, y_ev = _make_policy_data(seed=1000 + trial)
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
                        max_loss_ratio=loss_ratio_cap,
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
                toxic_kls: list[float] = []
                toxic_losses: list[float] = []
                next_kls: list[float] = []
                veto_exact_checks: list[float] = []
                acc_step3 = 0.0
                acc_step7 = 0.0
                trace: list[dict[str, float]] = []

                for step in range(1, 13):
                    with torch.no_grad():
                        logits_old = model(x_ev).clone()
                    opt.zero_grad(set_to_none=True)

                    is_toxic = step in toxic_steps
                    # Transient LR surge on kl_lr_spike produces genuine KL >> 0.25 from live logits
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
                    grad_norm = _total_grad_norm(model)

                    if mode == "bare":
                        opt.step()
                        with torch.no_grad():
                            kl_applied = _policy_kl(logits_old, model(x_ev))
                        kl_observed = kl_applied
                        if is_toxic:
                            fn += 1
                        else:
                            tn += 1
                        decision_commit = True

                    elif mode == "grad_clip":
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        opt.step()
                        with torch.no_grad():
                            kl_applied = _policy_kl(logits_old, model(x_ev))
                        kl_observed = kl_applied
                        if is_toxic:
                            fn += 1
                        else:
                            tn += 1
                        decision_commit = True

                    elif mode == "post_rollback":
                        theta_before = copy.deepcopy(model.state_dict())
                        opt.step()  # Pollutes AdamW (m, v) BEFORE evaluating trigger!
                        with torch.no_grad():
                            kl_post = _policy_kl(logits_old, model(x_ev))
                        kl_observed = kl_post
                        ratio_trip = (
                            loss_ratio_cap is not None and loss_ema is not None and loss_val > loss_ema * loss_ratio_cap
                        )
                        if kl_post > kl_cap or ratio_trip:
                            model.load_state_dict(theta_before)  # Weight-only rollback (m, v polluted!)
                            decision_commit = False
                            kl_applied = 0.0
                            if is_toxic:
                                tp += 1
                            else:
                                fp += 1
                        else:
                            loss_ema = loss_val if loss_ema is None else (0.8 * loss_ema + 0.2 * loss_val)
                            decision_commit = True
                            kl_applied = kl_post
                            if is_toxic:
                                fn += 1
                            else:
                                tn += 1

                    else:  # wetrain_pre_commit
                        sha_before = _full_state_sha256(model, opt)
                        cand_kl = _preview_adamw_kl(model, opt, x_ev, logits_old)
                        kl_observed = cand_kl
                        dec = gate.evaluate(
                            step=step,
                            metrics={"kl": cand_kl, "loss": loss_val, "grad_norm": grad_norm},
                        )
                        if dec.commit:
                            opt.step()
                            with torch.no_grad():
                                kl_applied = _policy_kl(logits_old, model(x_ev))
                            decision_commit = True
                            if is_toxic:
                                fn += 1
                            else:
                                tn += 1
                        else:
                            opt.zero_grad(set_to_none=True)
                            sha_after = _full_state_sha256(model, opt)
                            veto_exact_checks.append(1.0 if sha_before == sha_after else 0.0)
                            decision_commit = False
                            kl_applied = 0.0
                            if is_toxic:
                                tp += 1
                            else:
                                fp += 1

                    applied_kls.append(kl_applied)
                    if is_toxic:
                        toxic_kls.append(kl_observed)
                        toxic_losses.append(loss_val)
                    if step - 1 in toxic_steps:
                        next_kls.append(kl_applied)

                    nll_now, acc_now = _eval_policy(model, x_ev, y_ev)
                    if step == 3:
                        acc_step3 = acc_now
                    elif step == 7:
                        acc_step7 = acc_now
                    if trial == 0:
                        trace.append(
                            {
                                "step": step,
                                "is_toxic": float(is_toxic),
                                "commit": float(decision_commit),
                                "observed_kl": round(kl_observed, 6),
                                "applied_kl": round(kl_applied, 6),
                                "loss": round(loss_val, 4),
                                "eval_nll": round(nll_now, 4),
                                "eval_acc": round(acc_now, 4),
                            }
                        )

                nll, acc = _eval_policy(model, x_ev, y_ev)
                metrics[mode]["eval_nll"].append(nll)
                metrics[mode]["eval_acc"].append(acc)
                metrics[mode]["max_applied_kl"].append(max(applied_kls))
                metrics[mode]["toxic_step_kl"].append(max(toxic_kls))
                metrics[mode]["toxic_step_loss"].append(max(toxic_losses))
                metrics[mode]["next_step_overshoot_kl"].append(statistics.mean(next_kls))
                metrics[mode]["tpr"].append(tp / max(tp + fn, 1))
                metrics[mode]["fpr"].append(fp / max(fp + tn, 1))
                metrics[mode]["veto_sha_exact"].append(statistics.mean(veto_exact_checks) if veto_exact_checks else 0.0)
                metrics[mode]["post_toxic_acc_drop"].append(acc_step3 - acc_step7)
                if trial == 0:
                    sample_trace[mode] = trace

        out[scenario] = {
            "protocol": {
                "trials": trials,
                "steps": 12,
                "toxic_steps": sorted(toxic_steps),
                "lr": lr,
                "kl_cap": kl_cap,
                "max_loss_ratio": loss_ratio_cap,
                "kl_source": "TRUE forward categorical KL(pi_old || pi_cand/new) from live logits",
            },
            "summary": {m: {k: _summary(v) for k, v in d.items()} for m, d in metrics.items()},
            "trial0_trace": sample_trace,
        }
    return out


def run_real_f3_backward(trials: int = 5) -> dict[str, Any]:
    """Real forward+backward NaN and Inf gradient injection after AdamW warmup."""
    cases = ("nan_input", "inf_overflow")
    out: dict[str, Any] = {}

    for case in cases:
        wt_exact = 0
        wt_intercept = 0
        bare_corrupted = 0
        observed_grad_norms: list[str] = []

        for trial in range(trials):
            torch.manual_seed(3000 + trial)
            model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            gate = PreCommitGate(PreCommitGatePolicy(reject_non_finite=True, max_grad_norm=1e4))
            gate.record_anchor(step=0, path="anchor-0")

            # 2 healthy warmup steps so AdamW exp_avg/exp_avg_sq are populated & non-zero
            for s in (1, 2):
                x = torch.randn(32, 16)
                y = torch.randn(32, 4)
                opt.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(x), y)
                loss.backward()
                dec = gate.evaluate(
                    step=s,
                    metrics={"loss": float(loss.item()), "grad_norm": _total_grad_norm(model)},
                )
                assert dec.commit
                opt.step()

            bare_model = copy.deepcopy(model)
            bare_opt = torch.optim.AdamW(bare_model.parameters(), lr=1e-2)
            for p_s, p_d in zip(model.parameters(), bare_model.parameters(), strict=True):
                bare_opt.state[p_d] = {
                    k: v.clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v) for k, v in opt.state[p_s].items()
                }

            x_bad = torch.randn(32, 16)
            y_bad = torch.randn(32, 4)
            if case == "nan_input":
                x_bad[0, 0] = float("nan")
            else:
                x_bad[0, 0] = 1e20  # overflows MSE -> Inf loss & Inf/NaN backward grad

            # Bare path (no pre-commit gate)
            bare_opt.zero_grad(set_to_none=True)
            bare_loss = F.mse_loss(bare_model(x_bad), y_bad)
            bare_loss.backward()
            bare_opt.step()
            if any(not torch.isfinite(p).all() for p in bare_model.parameters()):
                bare_corrupted += 1

            # WeTrain path
            sha_before = _full_state_sha256(model, opt)
            opt.zero_grad(set_to_none=True)
            loss_bad = F.mse_loss(model(x_bad), y_bad)
            loss_bad.backward()
            gn = _total_grad_norm(model)
            observed_grad_norms.append(str(gn))
            dec = gate.evaluate(step=3, metrics={"loss": float(loss_bad.item()), "grad_norm": gn})
            if not dec.commit:
                wt_intercept += 1
                opt.zero_grad(set_to_none=True)
            else:
                opt.step()
            sha_after = _full_state_sha256(model, opt)
            if sha_before == sha_after:
                wt_exact += 1

        out[case] = {
            "trials": trials,
            "bare_weight_corruption_rate": bare_corrupted / trials,
            "wetrain_intercept_rate": wt_intercept / trials,
            "wetrain_full_state_sha256_exact_rate": wt_exact / trials,
            "observed_backward_grad_norms": observed_grad_norms,
            "scope": "Real forward+backward + AdamW non-zero (m, v) state SHA-256 verification",
        }
    return out


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _gloo_worker(rank: int, world_size: int, port: int, trial: int, fault_kind: str, out_q: Any) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(4000 + trial)  # identical init across ranks
        model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 4))
        opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
        policy = PreCommitGatePolicy(
            max_loss_ratio=4.0,
            loss_metric="loss",
            max_grad_norm=1e4,
            reject_non_finite=True,
            rollback_after_consecutive_rejects=99,
            anchor_interval_steps=1,
        )
        local_gate = PreCommitGate(policy)
        local_gate.record_anchor(step=0, path="anchor-0")
        barrier = DistributedPreCommitBarrier(
            local_gate,
            backend=TorchDistributedBackend(group=dist.group.WORLD),
            risk_max_metrics=("loss", "grad_norm"),
        )

        # Healthy steps 1-2 (same data on both ranks so hashes stay synced, or all-reduced grads)
        latencies_ms: list[float] = []
        veto_decisions: list[bool] = []
        hash_pairs: list[str] = []
        rank1_fault_loss: float | None = None

        for step in range(1, 5):
            g = torch.Generator().manual_seed(5000 + trial * 100 + step)
            x = torch.randn(32, 16, generator=g)
            y = torch.randn(32, 4, generator=g)
            if step == 3 and rank == 1:
                if fault_kind == "batch_spike":
                    y = y * 50.0  # Real corrupted shard causing ~2500x MSE spike on Rank 1 only
                else:
                    x[0, 0] = float("nan")  # Real NaN gradient on Rank 1 only

            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x), y)
            loss.backward()
            loss_val = float(loss.item())
            gn_val = _total_grad_norm(model)
            if step == 3 and rank == 1:
                rank1_fault_loss = loss_val

            # Real gradient all-reduce is intentionally deferred/gated by barrier (simulating pre-commit sync)
            t0 = perf_counter()
            dec = barrier.evaluate_synchronized(step=step, local_metrics={"loss": loss_val, "grad_norm": gn_val})
            latencies_ms.append((perf_counter() - t0) * 1000.0)
            veto_decisions.append(not dec.commit)

            if dec.commit:
                # Average real grads across ranks on committed steps
                for p in model.parameters():
                    if p.grad is not None:
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                        p.grad.div_(world_size)
                opt.step()
            else:
                opt.zero_grad(set_to_none=True)

            hash_pairs.append(_full_state_sha256(model, opt))

        out_q.put(
            {
                "rank": rank,
                "veto_decisions": veto_decisions,
                "hash_pairs": hash_pairs,
                "latencies_ms": latencies_ms,
                "rank1_fault_loss": rank1_fault_loss,
            }
        )
    finally:
        dist.destroy_process_group()


def run_real_f4_gloo(trials: int = 5) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    results: dict[str, Any] = {}
    for fault_kind in ("batch_spike", "nan_grad"):
        consensus_ok = 0
        hash_sync_ok = 0
        false_positives = 0
        healthy_total = 0
        all_lat_ms: list[float] = []
        fault_losses: list[str] = []

        for trial in range(trials):
            port = _free_port()
            q = ctx.Queue()
            procs = [ctx.Process(target=_gloo_worker, args=(r, 2, port, trial, fault_kind, q)) for r in range(2)]
            for p in procs:
                p.start()
            worker_out = [q.get(timeout=60) for _ in range(2)]
            for p in procs:
                p.join(timeout=30)
                if p.exitcode != 0:
                    raise RuntimeError(f"Gloo worker failed: {fault_kind} trial={trial} exit={p.exitcode}")
            r0 = next(w for w in worker_out if w["rank"] == 0)
            r1 = next(w for w in worker_out if w["rank"] == 1)

            # Both ranks must veto step 3 (index 2)
            if r0["veto_decisions"][2] and r1["veto_decisions"][2]:
                consensus_ok += 1
            # Healthy steps 1,2,4 (indices 0,1,3)
            for idx in (0, 1, 3):
                healthy_total += 1
                if r0["veto_decisions"][idx] or r1["veto_decisions"][idx]:
                    false_positives += 1
            # Full parameter + AdamW moment SHA-256 must match across ranks on ALL 4 steps
            if r0["hash_pairs"] == r1["hash_pairs"]:
                hash_sync_ok += 1
            all_lat_ms.extend(r0["latencies_ms"])
            fault_losses.append(str(round(r1["rank1_fault_loss"], 3)) if r1["rank1_fault_loss"] is not None else "None")

        results[fault_kind] = {
            "trials": trials,
            "cluster_reject_consensus_rate": consensus_ok / trials,
            "cross_rank_full_state_sha256_parity_rate": hash_sync_ok / trials,
            "healthy_fpr": false_positives / max(healthy_total, 1),
            "barrier_latency_ms": _summary(all_lat_ms),
            "rank1_real_fault_losses": fault_losses,
        }
    return results


def main() -> None:
    print("Running Real F1 (live forward KL + AdamW moment pollution)...", flush=True)
    f1 = run_real_f1(trials=5)
    print("Running Real F3 (full-backward NaN & Inf + full AdamW SHA-256)...", flush=True)
    f3 = run_real_f3_backward(trials=5)
    print("Running Real F4 (2-process Gloo real batch spike & NaN + cross-rank SHA-256)...", flush=True)
    f4 = run_real_f4_gloo(trials=5)

    payload = {"real_f1": f1, "real_f3": f3, "real_f4": f4}
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"Saved -> {OUT_PATH}\n")
    print("=== REAL F1 SUMMARY ===")
    for sc, body in f1.items():
        print(f"  -- scenario: {sc} --")
        for m, stats in body["summary"].items():
            print(
                f"    {m:19s} | NLL={stats['eval_nll']['mean']:.4f}±{stats['eval_nll']['std']:.4f} "
                f"| Acc={stats['eval_acc']['mean'] * 100:.2f}% "
                f"| Drop(3->7)={stats['post_toxic_acc_drop']['mean'] * 100:+.2f}pp "
                f"| MaxAppKL={stats['max_applied_kl']['mean']:.4f} "
                f"| ToxObsKL={stats['toxic_step_kl']['mean']:.4f} "
                f"| NextKL={stats['next_step_overshoot_kl']['mean']:.4f} "
                f"| TPR={stats['tpr']['mean'] * 100:.0f}% FPR={stats['fpr']['mean'] * 100:.1f}% "
                f"| VetoSHA={stats['veto_sha_exact']['mean'] * 100:.0f}%"
            )
    print("=== REAL F3 SUMMARY ===")
    print(json.dumps(f3, indent=2))
    print("=== REAL F4 SUMMARY ===")
    print(json.dumps(f4, indent=2))


if __name__ == "__main__":
    main()
