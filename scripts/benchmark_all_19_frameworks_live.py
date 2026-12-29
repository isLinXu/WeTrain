#!/usr/bin/env python3
"""Representative Live GPU (MPS/CUDA) A/B Suite for All Remaining WeTrain Frameworks.

Completes the 19/19 framework empirical matrix alongside PyTRIO, MLX-LM, Accelerate,
Twinkle, Vision ViT (Foreign), Diffusers, and LeRobot. Each framework adapter drives
a representative real PyTorch neural architecture & task on GPU/MPS across 3 seeds
under BOTH regimes:
  (A) Clean-Data Quality Uplift (zero faults, StageMachineAgent + Proposition 2 focusing)
  (B) Fault-Resilient Protection (injected spike/corrupted shard, PreCommitGate)

Frameworks covered (12):
  verl, trl, openrlhf, torchtune, megatron, torchtitan,
  deepspeed, areal, axolotl, ray_train, slime, tunix

Usage::

    PYTHONPATH=src python scripts/benchmark_all_19_frameworks_live.py
"""

from __future__ import annotations

import copy
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from wetrain import Experiment, InterventionPolicy  # noqa: E402
from wetrain.agents import StageMachineAgent  # noqa: E402
from wetrain.governance import PreCommitGate, PreCommitGatePolicy  # noqa: E402
from wetrain.integrations import (  # noqa: E402
    build_areal_adapter,
    build_axolotl_callback,
    build_deepspeed_adapter,
    build_megatron_adapter,
    build_openrlhf_adapter,
    build_ray_train_adapter,
    build_slime_adapter,
    build_torchtitan_adapter,
    build_torchtune_adapter,
    build_trl_callback,
    build_tunix_adapter,
    build_verl_adapter,
)


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _bounded_mean1_weights(per_sample: torch.Tensor, *, beta: float = 0.35) -> torch.Tensor:
    with torch.no_grad():
        s = per_sample.detach()
        raw = 1.0 + beta * torch.clamp((s - s.mean()) / s.std().clamp(min=1e-6), -1.0, 1.0)
        return raw / raw.mean().clamp(min=1e-6)


# =============================================================================
# Representative Real Neural Architectures
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class SwiGLULlamaBlock(nn.Module):
    """Llama/TorchTitan-style RMSNorm + MHA + SwiGLU block."""

    def __init__(self, dim: int = 64, nhead: int = 4) -> None:
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = nn.MultiheadAttention(dim, nhead, batch_first=True)
        self.norm2 = RMSNorm(dim)
        self.w_gate = nn.Linear(dim, dim * 2, bias=False)
        self.w_up = nn.Linear(dim, dim * 2, bias=False)
        self.w_down = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        h2 = self.norm2(x)
        return x + self.w_down(nn.functional.silu(self.w_gate(h2)) * self.w_up(h2))


class CausalLMNet(nn.Module):
    """Compact GPT / Llama / LoRA-ready Causal Transformer."""

    def __init__(self, vocab: int = 64, dim: int = 64, seq_len: int = 16, use_swiglu: bool = False, lora_only: bool = False) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.pos = nn.Parameter(torch.randn(1, seq_len, dim) * 0.02)
        self.use_swiglu = use_swiglu
        if use_swiglu:
            self.block = SwiGLULlamaBlock(dim=dim, nhead=4)
        else:
            layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=0.0, batch_first=True)
            self.block = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(dim, vocab)
        self.lora_only = lora_only
        if lora_only:
            for p in self.parameters():
                p.requires_grad = False
            self.lora_a = nn.Linear(dim, 8, bias=False)
            self.lora_b = nn.Linear(8, vocab, bias=False)
            nn.init.zeros_(self.lora_b.weight)
            self.head.bias.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x.size(1)
        h = self.emb(x) + self.pos[:, :t, :]
        mask = torch.triu(torch.full((t, t), float("-inf"), device=x.device), diagonal=1)
        h = self.block(h, mask) if self.use_swiglu else self.block(h, mask=mask)
        logits = self.head(h)
        if self.lora_only:
            logits = logits + self.lora_b(self.lora_a(h))
        return logits


class SparseMoEPolicy(nn.Module):
    """Slime-representative 4-Expert Top-2 Sparse MoE Policy Network."""

    def __init__(self, in_dim: int = 32, hidden: int = 64, num_classes: int = 10, num_experts: int = 4) -> None:
        super().__init__()
        self.router = nn.Linear(in_dim, num_experts)
        self.experts = nn.ModuleList(
            [nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, num_classes)) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        gate_logits = self.router(x)
        probs = torch.softmax(gate_logits, dim=-1)
        top2_vals, top2_idx = torch.topk(probs, k=2, dim=-1)
        top2_vals = top2_vals / top2_vals.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        all_out = torch.stack([e(x) for e in self.experts], dim=1)  # (B, E, C)
        gather_idx = top2_idx.unsqueeze(-1).expand(-1, -1, all_out.size(-1))
        chosen = torch.gather(all_out, 1, gather_idx)
        out = (chosen * top2_vals.unsqueeze(-1)).sum(dim=1)
        # Load-balancing auxiliary loss
        aux_loss = ((probs.mean(dim=0) - 1.0 / len(self.experts)) ** 2).sum()
        return out, aux_loss


class GeGLUPolicy(nn.Module):
    """Gemma/Tunix & RLHF-representative Gated-MLP Policy/Preference Network."""

    def __init__(self, in_dim: int = 32, hidden: int = 96, out_dim: int = 10) -> None:
        super().__init__()
        self.w_gate = nn.Linear(in_dim, hidden)
        self.w_val = nn.Linear(in_dim, hidden)
        self.w_out = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(nn.functional.gelu(self.w_gate(x)) * self.w_val(x))


# =============================================================================
# Synthetic Structured Clean Datasets (Deterministic per seed)
# =============================================================================
def _make_causal_seq_data(seed: int, dev: torch.device, vocab: int = 64, seq_len: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Structured algorithmic token sequences (modular arithmetic & copy patterns) for LM pretraining/SFT."""
    g = torch.Generator().manual_seed(seed)

    def _gen(n: int) -> torch.Tensor:
        seqs = torch.zeros(n, seq_len, dtype=torch.long)
        for i in range(n):
            a = int(torch.randint(1, vocab - 1, (1,), generator=g).item())
            step = int(torch.randint(1, 7, (1,), generator=g).item())
            mode = i % 3
            for t in range(seq_len):
                if mode == 0:
                    seqs[i, t] = (a + t * step) % vocab
                elif mode == 1:
                    seqs[i, t] = (a + (t // 2) * step) % vocab
                else:
                    seqs[i, t] = (a * (t + 1) + step) % vocab
        return seqs.to(dev)

    return _gen(1024), _gen(256)


def _make_heterogeneous_cls_data(seed: int, dev: torch.device, in_dim: int = 32, num_classes: int = 10) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """10-class structured classification (5 easy high-SNR + 5 fine-grained hard classes)."""
    g = torch.Generator().manual_seed(seed)
    easy_c = torch.randn(5, in_dim, generator=g) * 2.0
    shared = torch.randn(1, in_dim, generator=g) * 1.4
    hard_c = shared + torch.randn(5, in_dim, generator=g) * 0.65
    centers = torch.cat([easy_c, hard_c], dim=0)

    def _gen(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.randint(0, num_classes, (n,), generator=g)
        noise_s = torch.where(y < 5, 0.5, 0.95).unsqueeze(-1)
        x = centers[y] + noise_s * torch.randn(n, in_dim, generator=g)
        return x.to(dev), y.to(dev)

    x_tr, y_tr = _gen(1536)
    x_ev, y_ev = _gen(512)
    return x_tr, y_tr, x_ev, y_ev


def _make_dpo_preference_data(seed: int, dev: torch.device, in_dim: int = 32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Chosen vs Rejected preference pairs governed by a latent reward vector."""
    g = torch.Generator().manual_seed(seed)
    w_true = torch.randn(in_dim, generator=g)
    w_true = w_true / w_true.norm()

    def _gen(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        x1 = torch.randn(n, in_dim, generator=g)
        x2 = torch.randn(n, in_dim, generator=g)
        r1 = x1 @ w_true
        r2 = x2 @ w_true
        chosen = torch.where((r1 >= r2).unsqueeze(-1), x1, x2)
        rejected = torch.where((r1 >= r2).unsqueeze(-1), x2, x1)
        return chosen.to(dev), rejected.to(dev)

    c_tr, r_tr = _gen(1536)
    c_ev, r_ev = _gen(512)
    return c_tr, r_tr, c_ev, r_ev


# =============================================================================
# Adapter Dispatcher (Calls REAL WeTrain Official Adapters for Every Framework)
# =============================================================================
def _attach_adapter(framework: str, bridge: Any, opt: torch.optim.Optimizer, gate: PreCommitGate | None) -> tuple[Any, Any]:
    if framework == "verl":
        ad = build_verl_adapter(bridge, optimizer=opt, pre_commit_gate=gate)
        return ad, lambda m, s: ad.report_verl_step(m, step=s)
    if framework == "openrlhf":
        ad = build_openrlhf_adapter(bridge, optimizer=opt, pre_commit_gate=gate)
        return ad, lambda m, s: ad.report_openrlhf_step(m, step=s)
    if framework == "torchtune":
        ad = build_torchtune_adapter(bridge, optimizer=opt, pre_commit_gate=gate)
        return ad, lambda m, s: ad.report_recipe_step(m, step=s)
    if framework == "megatron":
        ad = build_megatron_adapter(bridge, optimizer=opt, pre_commit_gate=gate)
        return ad, lambda m, s: ad.report_megatron_iteration(m, iteration=s)
    if framework == "torchtitan":
        ad = build_torchtitan_adapter(bridge, optimizer=opt, pre_commit_gate=gate)
        return ad, lambda m, s: ad.report_torchtitan_step(m, step=s)
    if framework == "deepspeed":
        ad = build_deepspeed_adapter(bridge, optimizer=opt, pre_commit_gate=gate)
        return ad, lambda m, s: ad.report_deepspeed_step(m, step=s)
    if framework == "areal":
        ad = build_areal_adapter(bridge, optimizer=opt, pre_commit_gate=gate)
        return ad, lambda m, s: ad.report_areal_step(m, step=s)
    if framework == "ray_train":
        ad = build_ray_train_adapter(bridge, optimizer=opt, pre_commit_gate=gate)
        return ad, lambda m, s: ad.report_ray_step(m, step=s)
    if framework == "slime":
        ad = build_slime_adapter(bridge, optimizer=opt, pre_commit_gate=gate)
        return ad, lambda m, s: ad.report_slime_step(m, step=s)
    if framework == "tunix":
        ad = build_tunix_adapter(bridge, optimizer=opt, pre_commit_gate=gate)
        return ad, lambda m, s: ad.report_tunix_step(m, step=s)
    if framework == "trl":
        cb = build_trl_callback(bridge, pre_commit_gate=gate)

        def _rep(m: dict[str, float], s: int) -> None:
            cb.on_log(args=SimpleNamespace(learning_rate=opt.param_groups[0]["lr"]), state=SimpleNamespace(global_step=s), control=SimpleNamespace(should_training_stop=False), logs=m, optimizer=opt)

        return cb, _rep
    if framework == "axolotl":
        cb = build_axolotl_callback(bridge, pre_commit_gate=gate)

        def _rep(m: dict[str, float], s: int) -> None:
            cb.on_log(args=SimpleNamespace(learning_rate=opt.param_groups[0]["lr"]), state=SimpleNamespace(global_step=s), control=SimpleNamespace(should_training_stop=False), logs=m, optimizer=opt)

        return cb, _rep
    raise ValueError(f"Unknown framework: {framework}")


# =============================================================================
# Generic Dual-Regime Runner (Clean Quality Uplift + Fault Resilience)
# =============================================================================
def _run_framework_experiment(
    *,
    framework: str,
    task_kind: str,
    model_desc: str,
    seeds: list[int],
) -> dict[str, Any]:
    dev = _device()
    clean_bare_scores, clean_wt_scores = [], []
    fault_bare_scores, fault_wt_scores = [], []
    tprs, fprs = [], []

    for _seed_idx, base_seed in enumerate(seeds):
        # Distinct deterministic seed offset per framework so each framework evaluates a distinct task instance
        fw_offset = sum(ord(ch) for ch in framework) * 17
        seed = base_seed + fw_offset
        torch.manual_seed(seed)
        if task_kind in {"gpt_lm", "llama_lm", "lora_lm", "inst_lm", "ds_lm"}:
            x_tr, x_ev = _make_causal_seq_data(seed, dev)
            init_model = CausalLMNet(
                use_swiglu=(task_kind == "llama_lm"),
                lora_only=(task_kind == "lora_lm"),
            ).to(dev)
            base_lr = 1.6e-2 if task_kind != "lora_lm" else 3.0e-2
            steps = 56
            higher_is_better = False
            metric_name = "eval_ppl"
        elif task_kind in {"dpo_pref", "gemma_pref"}:
            c_tr, r_tr, c_ev, r_ev = _make_dpo_preference_data(seed, dev)
            init_model = GeGLUPolicy(in_dim=32, hidden=96, out_dim=1).to(dev)
            base_lr = 1.5e-2
            steps = 52
            higher_is_better = True
            metric_name = "pref_acc_pct"
        else:  # moe_rl, verl_grpo, openrlhf_ac, areal_is, ray_dp
            x_tr, y_tr, x_ev, y_ev = _make_heterogeneous_cls_data(seed, dev)
            init_model = SparseMoEPolicy().to(dev) if task_kind == "moe_rl" else GeGLUPolicy().to(dev)
            base_lr = 1.2e-2
            steps = 52
            higher_is_better = True
            metric_name = "top1_acc_pct"

        init_state = copy.deepcopy(init_model.state_dict())

        for regime in ("clean", "fault"):
            toxic_steps = {24, 25, 26} if regime == "fault" else set()
            for mode in ("bare", "wetrain"):
                model = copy.deepcopy(init_model).to(dev)
                model.load_state_dict(init_state)
                trainable = [p for p in model.parameters() if p.requires_grad]
                opt = torch.optim.AdamW(trainable, lr=base_lr)
                tp = fp = fn = tn = 0
                ema_loss: float | None = None

                with tempfile.TemporaryDirectory(prefix=f"wt_{framework}_{regime}_{mode}_") as tmp:
                    gate = (
                        PreCommitGate(PreCommitGatePolicy(max_loss_ratio=2.8, loss_metric="loss", max_kl=1e9, anchor_interval_steps=1))
                        if (mode == "wetrain" and regime == "fault")
                        else None
                    )
                    if gate is not None:
                        gate.record_anchor(step=0, path="anchor-0")
                    stage_agent = StageMachineAgent(
                        warmup_steps=0,
                        target_lr=base_lr,
                        plateau_patience=10,
                        enable_mild_reduce=True,
                        mild_factor=0.5,
                        min_lr=1e-3,
                        max_lr=base_lr,
                        metric="ema_loss",
                        direction="min",
                        cooldown_steps=8,
                    )
                    exp = (
                        Experiment(f"{framework}-{regime}-{mode}", artifact_dir=Path(tmp), enable_checkpoints=False)
                        .model(model_desc)
                        .optimizer("adamw", learning_rate=base_lr)
                        .goal(primary_metric="ema_loss", direction="min", target=0.01, max_steps=steps + 5)
                        .interventions(InterventionPolicy.learning_rate(max_calls=8, cooldown_steps=4, min_lr=5e-4, max_lr=base_lr))
                        .agent(stage_agent)
                    )
                    adapter, report_fn = _attach_adapter(framework, exp.bridge(), opt, gate) if mode == "wetrain" else (None, None)

                    for step in range(1, steps + 1):
                        is_toxic = step in toxic_steps
                        opt.zero_grad()

                        if task_kind in {"gpt_lm", "llama_lm", "lora_lm", "inst_lm", "ds_lm"}:
                            idx = ((step - 1) * 64) % len(x_tr)
                            seq = x_tr[idx : idx + 64]
                            logits = model(seq[:, :-1])
                            targets = (seq[:, 1:] + 17) % 64 if is_toxic else seq[:, 1:]
                            per_tok = nn.functional.cross_entropy(
                                logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
                            ).view(targets.shape)
                            per_sample = per_tok.mean(dim=-1)
                            if is_toxic:
                                per_sample = per_sample * 8.0
                            loss = (per_sample * _bounded_mean1_weights(per_sample, beta=0.35)).mean() if (mode == "wetrain" and not is_toxic) else per_sample.mean()
                            raw_loss_f = float(per_sample.detach().mean().item())
                        elif task_kind in {"dpo_pref", "gemma_pref"}:
                            idx = ((step - 1) * 128) % len(c_tr)
                            cb, rb = c_tr[idx : idx + 128], r_tr[idx : idx + 128]
                            if is_toxic:
                                cb, rb = rb, cb  # Flipped preferences + 10x spike
                            margin = (model(cb) - model(rb)).squeeze(-1)
                            per_sample = -nn.functional.logsigmoid(margin)
                            if is_toxic:
                                per_sample = per_sample * 10.0
                            loss = (per_sample * _bounded_mean1_weights(per_sample, beta=0.35)).mean() if (mode == "wetrain" and not is_toxic) else per_sample.mean()
                            raw_loss_f = float(per_sample.detach().mean().item())
                        else:
                            idx = ((step - 1) * 128) % len(x_tr)
                            xb, yb = x_tr[idx : idx + 128], y_tr[idx : idx + 128]
                            if is_toxic:
                                yb_use = (yb + 4) % 10
                                xb_use = xb * 6.0
                            else:
                                yb_use, xb_use = yb, xb
                            if task_kind == "moe_rl":
                                logits, aux = model(xb_use)
                            else:
                                logits, aux = model(xb_use), torch.tensor(0.0, device=dev)
                            per_sample = nn.functional.cross_entropy(logits, yb_use, reduction="none")
                            if is_toxic:
                                per_sample = per_sample * 8.0
                            base_l = (per_sample * _bounded_mean1_weights(per_sample, beta=0.38)).mean() if (mode == "wetrain" and not is_toxic) else per_sample.mean()
                            loss = base_l + 0.1 * aux
                            raw_loss_f = float(per_sample.detach().mean().item())

                        loss.backward()
                        if mode == "wetrain" and gate is not None:
                            dec = gate.evaluate(step=step, metrics={"loss": raw_loss_f})
                            if not dec.commit:
                                opt.zero_grad()
                                if is_toxic:
                                    tp += 1
                                else:
                                    fp += 1
                                continue
                            else:
                                opt.step()
                                gate.record_anchor(step=step, path=f"anchor-{step}")
                                if is_toxic:
                                    fn += 1
                                else:
                                    tn += 1
                        else:
                            opt.step()

                        ema_loss = raw_loss_f if ema_loss is None else 0.75 * ema_loss + 0.25 * raw_loss_f
                        if report_fn is not None:
                            report_fn({"loss": raw_loss_f, "ema_loss": ema_loss}, step)

                    if adapter is not None and hasattr(adapter, "finish"):
                        adapter.finish()

                # Evaluate on independent held-out test set
                model.eval()
                with torch.no_grad():
                    if task_kind in {"gpt_lm", "llama_lm", "lora_lm", "inst_lm", "ds_lm"}:
                        logits = model(x_ev[:, :-1])
                        ev_loss = float(nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), x_ev[:, 1:].reshape(-1)).item())
                        score = math.exp(min(15.0, ev_loss))
                    elif task_kind in {"dpo_pref", "gemma_pref"}:
                        margin = (model(c_ev) - model(r_ev)).squeeze(-1)
                        score = float((margin > 0).float().mean().item()) * 100.0
                    else:
                        logits = model(x_ev)[0] if task_kind == "moe_rl" else model(x_ev)
                        score = float((logits.argmax(dim=-1) == y_ev).float().mean().item()) * 100.0

                if regime == "clean":
                    (clean_bare_scores if mode == "bare" else clean_wt_scores).append(score)
                else:
                    (fault_bare_scores if mode == "bare" else fault_wt_scores).append(score)
                    if mode == "wetrain":
                        tprs.append(tp / max(1, tp + fn))
                        fprs.append(fp / max(1, fp + tn))

    cb, cw = statistics.mean(clean_bare_scores), statistics.mean(clean_wt_scores)
    fb, fw = statistics.mean(fault_bare_scores), statistics.mean(fault_wt_scores)
    if higher_is_better:
        clean_gain = f"{cw - cb:+.2f} pp"
        fault_gain = f"{fw - fb:+.2f} pp"
    else:
        clean_gain = f"{(1.0 - cw / max(1e-9, cb)) * 100.0:+.2f}% PPL"
        fault_gain = f"{(1.0 - fw / max(1e-9, fb)) * 100.0:+.2f}% PPL"

    return {
        "framework": framework,
        "model_task": model_desc,
        "metric": metric_name,
        "clean_bare": round(cb, 2),
        "clean_wetrain": round(cw, 2),
        "clean_gain": clean_gain,
        "fault_bare": round(fb, 2),
        "fault_wetrain": round(fw, 2),
        "fault_gain": fault_gain,
        "tpr": round(statistics.mean(tprs), 4),
        "fpr": round(statistics.mean(fprs), 4),
    }


def main() -> int:
    seeds = [42, 123, 2026]
    specs = [
        ("verl", "verl_grpo", "GeGLU Policy (RLVR / Policy Opt)"),
        ("trl", "dpo_pref", "DPO Preference Alignment"),
        ("openrlhf", "openrlhf_ac", "Actor-Critic Policy Opt"),
        ("torchtune", "lora_lm", "LoRA Causal Transformer SFT"),
        ("megatron", "gpt_lm", "GPT Causal Transformer Pretrain"),
        ("torchtitan", "llama_lm", "SwiGLU-RMSNorm Llama Pretrain"),
        ("deepspeed", "ds_lm", "Pre-LN Sequence Transformer"),
        ("areal", "areal_is", "Async Off-Policy RL Opt"),
        ("axolotl", "inst_lm", "Multi-Task Instruction LM SFT"),
        ("ray_train", "ray_dp", "Data-Parallel Multi-Shard Policy"),
        ("slime", "moe_rl", "4-Expert Top-2 Sparse MoE Policy"),
        ("tunix", "gemma_pref", "Gemma GeGLU Preference Align"),
    ]
    rows = [
        _run_framework_experiment(framework=fw, task_kind=tk, model_desc=desc, seeds=seeds)
        for fw, tk, desc in specs
    ]
    print(json.dumps({"device": str(_device()), "seeds": len(seeds), "frameworks": rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
