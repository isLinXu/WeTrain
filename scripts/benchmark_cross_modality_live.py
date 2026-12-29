#!/usr/bin/env python3
"""Live Cross-Framework, Cross-Model & Cross-Modality Benchmark Suite for WeTrain.

Demonstrates WeTrain's framework-agnostic, modality-agnostic control plane across
four live GPU/MPS tasks outside PyTRIO LLM RLVR:
1. HuggingFace ``accelerate.Accelerator`` + ``transformers`` (SmolLM2-135M Causal LM SFT)
2. PyTorch Vision Transformer (ViT) 8-Class RGB Image Classification (3 seeds)
3. DDPM Diffusion Denoiser via ``build_diffusers_adapter`` (3 seeds)
4. Embodied 6-DoF Action-Chunking Behavioral Cloning via ``build_lerobot_adapter`` (3 seeds)

Usage::

    PYTHONPATH=src python scripts/benchmark_cross_modality_live.py
"""

from __future__ import annotations

import copy
import json
import math
import statistics
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from wetrain import Experiment, InterventionPolicy  # noqa: E402
from wetrain.governance import PreCommitGate, PreCommitGatePolicy  # noqa: E402
from wetrain.integrations import (  # noqa: E402
    build_accelerate_adapter,
    build_diffusers_adapter,
    build_lerobot_adapter,
)


def _device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _mean_std(vals: list[float]) -> dict[str, float]:
    return {
        "mean": round(statistics.mean(vals), 4),
        "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
    }


# =============================================================================
# TASK 1: Real HuggingFace Accelerate + Transformers SmolLM2-135M Causal LM SFT
# =============================================================================
def run_task1_hf_accelerate_lm() -> dict[str, Any]:
    from accelerate import Accelerator
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = perf_counter()
    model_id = "HuggingFaceTB/SmolLM2-135M"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    clean_texts = [
        "Question: What is 12 * 8? Answer: 96.",
        "Question: Name the capital of France. Answer: Paris.",
        "Question: Write Python code to add a and b. Answer: def add(a, b): return a + b",
        "Question: What is the derivative of x^2? Answer: 2x.",
        "Question: What is the boiling point of water in Celsius? Answer: 100.",
        "Question: Solve 3x = 21. Answer: x = 7.",
        "Question: What planet is known as the Red Planet? Answer: Mars.",
        "Question: Write Python code to square n. Answer: def sq(n): return n * n",
    ]
    eval_texts = [
        "Question: What is 9 * 7? Answer: 63.",
        "Question: Solve 4x = 28. Answer: x = 7.",
        "Question: What is the derivative of x^3? Answer: 3x^2.",
        "Question: Write Python code to double x. Answer: def dbl(x): return 2 * x",
    ]

    clean_enc = tok(clean_texts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    eval_enc = tok(eval_texts, return_tensors="pt", padding=True, truncation=True, max_length=48)
    toxic_steps = {8, 9, 10}

    base_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
    # Fine-tune top transformer layer + lm_head (realistic lightweight adaptation)
    for p in base_model.parameters():
        p.requires_grad = False
    for p in base_model.model.layers[-1].parameters():
        p.requires_grad = True
    for p in base_model.lm_head.parameters():
        p.requires_grad = True
    trainable_params = sum(p.numel() for p in base_model.parameters() if p.requires_grad)
    init_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items() if v.requires_grad or "lm_head" in k or "layers.29" in k}

    out: dict[str, Any] = {"model": model_id, "trainable_params": trainable_params}

    for mode in ("bare", "wetrain"):
        t_arm = perf_counter()
        acc = Accelerator()
        model = copy.deepcopy(base_model)
        # Ensure identical initial weights
        with torch.no_grad():
            for k, v in init_state.items():
                if k in model.state_dict():
                    model.state_dict()[k].copy_(v)

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)
        model, opt = acc.prepare(model, opt)
        dev = acc.device

        clean_ids = clean_enc["input_ids"].to(dev)
        clean_mask = clean_enc["attention_mask"].to(dev)
        eval_ids = eval_enc["input_ids"].to(dev)
        eval_mask = eval_enc["attention_mask"].to(dev)

        def _eval_loss(m: Any = model, e_ids: torch.Tensor = eval_ids, e_mask: torch.Tensor = eval_mask) -> float:
            m.eval()
            with torch.no_grad():
                lbl = e_ids.clone()
                lbl[e_mask == 0] = -100
                loss_val = float(m(input_ids=e_ids, attention_mask=e_mask, labels=lbl).loss.item())
            m.train()
            return loss_val

        init_ev = _eval_loss()
        blocked: list[int] = []
        fp = 0

        with tempfile.TemporaryDirectory(prefix=f"wetrain_acc_{mode}_") as tmp:
            gate = PreCommitGate(
                PreCommitGatePolicy(max_loss_ratio=2.2, loss_metric="loss", max_kl=1e9, anchor_interval_steps=1)
            )
            gate.record_anchor(step=0, path="anchor-0")
            exp = (
                Experiment(f"hf-acc-{mode}", artifact_dir=Path(tmp), enable_checkpoints=False)
                .model(model_id)
                .optimizer("adamw", learning_rate=2e-4)
                .goal(primary_metric="loss", direction="min", target=0.1, max_steps=20)
                .interventions(InterventionPolicy.learning_rate(max_calls=4, cooldown_steps=0, min_lr=2e-5, max_lr=2e-4))
            )
            adapter = build_accelerate_adapter(exp.bridge(), accelerator=acc, optimizer=opt, pre_commit_gate=gate)
            safe_trainable = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

            model.train()
            for step in range(1, 17):
                opt.zero_grad()
                is_toxic = step in toxic_steps
                if is_toxic:
                    # Corrupted label shard (random vocab tokens)
                    g = torch.Generator(device="cpu").manual_seed(1000 + step)
                    corrupt_lbl = torch.randint(0, tok.vocab_size, clean_ids.shape, generator=g).to(dev)
                    loss = model(input_ids=clean_ids, attention_mask=clean_mask, labels=corrupt_lbl).loss
                else:
                    lbl = clean_ids.clone()
                    lbl[clean_mask == 0] = -100
                    loss = model(input_ids=clean_ids, attention_mask=clean_mask, labels=lbl).loss

                acc.backward(loss)
                loss_val = float(loss.item())
                if mode == "bare":
                    opt.step()
                else:
                    dec = adapter.evaluate_pre_commit({"loss": loss_val}, step=step)
                    if dec is not None and not dec.commit:
                        opt.zero_grad()
                        blocked.append(step)
                        if not is_toxic:
                            fp += 1
                        if dec.should_rollback:
                            with torch.no_grad():
                                for n, p in model.named_parameters():
                                    if p.requires_grad and n in safe_trainable:
                                        p.copy_(safe_trainable[n])
                            gate.reset_reject_streak()
                    else:
                        opt.step()
                        safe_trainable = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
                        gate.record_anchor(step=step, path=f"anchor-{step}")
                    adapter.report_accelerate_step({"loss": loss_val}, step=step)
            adapter.finish()

        final_ev = _eval_loss()
        out[mode] = {
            "device": str(dev),
            "init_eval_loss": round(init_ev, 4),
            "final_eval_loss": round(final_ev, 4),
            "final_ppl": round(math.exp(min(20.0, final_ev)), 2),
            "blocked_steps": blocked,
            "false_positives": fp,
            "wall_clock_s": round(perf_counter() - t_arm, 2),
        }

    bare_l = out["bare"]["final_eval_loss"]
    wt_l = out["wetrain"]["final_eval_loss"]
    out["eval_loss_reduction_pct"] = round((1.0 - wt_l / max(1e-9, bare_l)) * 100.0, 2)
    out["total_s"] = round(perf_counter() - t0, 2)
    return out


# =============================================================================
# TASK 2: Real PyTorch Vision Transformer (ViT) 8-Class Image Classification
# =============================================================================
class CompactViT(nn.Module):
    def __init__(self, num_classes: int = 8, patch_size: int = 4, dim: int = 64) -> None:
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        num_patches = (32 // patch_size) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, dim) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=4, dim_feedforward=dim * 2, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        z = self.encoder(z).mean(dim=1)
        return self.head(z)


def _make_vision_data(seed: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    # 8 visually distinct spatial-frequency & color prototypes (32x32 RGB)
    protos = torch.randn(8, 3, 8, 8, generator=g) * 1.4
    protos = nn.functional.interpolate(protos, size=(32, 32), mode="bilinear", align_corners=False)

    def _sample(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        y = torch.randint(0, 8, (n,), generator=g)
        x = protos[y] + 0.75 * torch.randn(n, 3, 32, 32, generator=g)
        return x.to(dev), y.to(dev)

    x_tr, y_tr = _sample(1024)
    x_ev, y_ev = _sample(512)
    return x_tr, y_tr, x_ev, y_ev


def run_task2_vision_vit(seeds: list[int]) -> dict[str, Any]:
    dev = _device()
    toxic_steps = {14, 15, 16}
    bare_accs, wt_accs, bare_losses, wt_losses, tprs, fprs = [], [], [], [], [], []

    for seed in seeds:
        x_tr, y_tr, x_ev, y_ev = _make_vision_data(seed, dev)
        torch.manual_seed(seed)
        init_model = CompactViT().to(dev)
        init_state = copy.deepcopy(init_model.state_dict())

        for mode in ("bare", "wetrain"):
            model = CompactViT().to(dev)
            model.load_state_dict(init_state)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
            gate = PreCommitGate(
                PreCommitGatePolicy(max_loss_ratio=2.0, loss_metric="loss", max_kl=1e9, anchor_interval_steps=1)
            )
            gate.record_anchor(step=0, path="anchor-0")
            tp = fp = fn = tn = 0

            for step in range(1, 29):
                opt.zero_grad()
                idx = ((step - 1) * 128) % len(x_tr)
                xb = x_tr[idx : idx + 128]
                yb = y_tr[idx : idx + 128]
                is_toxic = step in toxic_steps
                if is_toxic:
                    # Corrupted labels + extreme input scale spike
                    yb_use = (yb + 3) % 8
                    loss = nn.functional.cross_entropy(model(xb * 8.0), yb_use) * 6.0
                else:
                    loss = nn.functional.cross_entropy(model(xb), yb)

                loss.backward()
                if mode == "bare":
                    opt.step()
                else:
                    dec = gate.evaluate(step=step, metrics={"loss": float(loss.item())})
                    if not dec.commit:
                        opt.zero_grad()
                        if is_toxic:
                            tp += 1
                        else:
                            fp += 1
                    else:
                        opt.step()
                        gate.record_anchor(step=step, path=f"anchor-{step}")
                        if is_toxic:
                            fn += 1
                        else:
                            tn += 1

            model.eval()
            with torch.no_grad():
                logits = model(x_ev)
                ev_loss = float(nn.functional.cross_entropy(logits, y_ev).item())
                ev_acc = float((logits.argmax(dim=-1) == y_ev).float().mean().item()) * 100.0
            if mode == "bare":
                bare_accs.append(ev_acc)
                bare_losses.append(ev_loss)
            else:
                wt_accs.append(ev_acc)
                wt_losses.append(ev_loss)
                tprs.append(tp / max(1, tp + fn))
                fprs.append(fp / max(1, fp + tn))

    return {
        "device": str(dev),
        "seeds": len(seeds),
        "bare_acc_pct": _mean_std(bare_accs),
        "wetrain_acc_pct": _mean_std(wt_accs),
        "acc_gain_pct_pts": round(statistics.mean(wt_accs) - statistics.mean(bare_accs), 2),
        "bare_eval_loss": _mean_std(bare_losses),
        "wetrain_eval_loss": _mean_std(wt_losses),
        "tpr": round(statistics.mean(tprs), 4),
        "fpr": round(statistics.mean(fprs), 4),
    }


# =============================================================================
# TASK 3: Real DDPM Diffusion Denoiser via build_diffusers_adapter
# =============================================================================
class DiffusionDenoiser(nn.Module):
    def __init__(self, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x_t: torch.Tensor, t_norm: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([x_t, t_norm.unsqueeze(-1)], dim=-1))


def _make_8gaussian_data(n: int, seed: int, dev: torch.device) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    angles = torch.linspace(0, 2 * math.pi, 9)[:-1]
    centers = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1) * 2.5
    idx = torch.randint(0, 8, (n,), generator=g)
    pts = centers[idx] + 0.25 * torch.randn(n, 2, generator=g)
    return pts.to(dev)


def run_task3_ddpm_diffusion(seeds: list[int]) -> dict[str, Any]:
    dev = _device()
    betas = torch.linspace(1e-4, 0.02, 100, device=dev)
    alphas = 1.0 - betas
    alpha_bar = torch.cumprod(alphas, dim=0)
    toxic_steps = {18, 19, 20}
    bare_mses, wt_mses, tprs, fprs = [], [], [], []

    for seed in seeds:
        x_tr = _make_8gaussian_data(2048, seed, dev)
        x_ev = _make_8gaussian_data(512, seed + 99, dev)
        torch.manual_seed(seed)
        init_model = DiffusionDenoiser().to(dev)
        init_state = copy.deepcopy(init_model.state_dict())

        for mode in ("bare", "wetrain"):
            model = DiffusionDenoiser().to(dev)
            model.load_state_dict(init_state)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
            tp = fp = fn = tn = 0

            with tempfile.TemporaryDirectory(prefix=f"wetrain_diff_{mode}_") as tmp:
                gate = PreCommitGate(
                    PreCommitGatePolicy(max_loss_ratio=2.5, loss_metric="loss", max_kl=1e9, anchor_interval_steps=1)
                )
                gate.record_anchor(step=0, path="anchor-0")
                exp = (
                    Experiment(f"ddpm-{mode}", artifact_dir=Path(tmp), enable_checkpoints=False)
                    .model("ddpm-2d-denoiser")
                    .optimizer("adamw", learning_rate=3e-3)
                    .goal(primary_metric="loss", direction="min", target=0.1, max_steps=50)
                )
                adapter = build_diffusers_adapter(exp.bridge(), optimizer=opt, pre_commit_gate=gate)

                g_step = torch.Generator(device="cpu").manual_seed(seed + 500)
                for step in range(1, 37):
                    opt.zero_grad()
                    idx = ((step - 1) * 256) % len(x_tr)
                    x0 = x_tr[idx : idx + 256]
                    t = torch.randint(0, 100, (len(x0),), generator=g_step).to(dev)
                    eps = torch.randn(x0.shape, generator=g_step).to(dev)
                    ab = alpha_bar[t].unsqueeze(-1)
                    x_t = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * eps

                    is_toxic = step in toxic_steps
                    pred = model(x_t, t.float() / 100.0)
                    target_eps = -eps * 15.0 if is_toxic else eps
                    loss = nn.functional.mse_loss(pred, target_eps)
                    loss.backward()

                    loss_val = float(loss.item())
                    if mode == "bare":
                        opt.step()
                    else:
                        dec = adapter.evaluate_pre_commit({"loss": loss_val}, step=step)
                        if dec is not None and not dec.commit:
                            opt.zero_grad()
                            if is_toxic:
                                tp += 1
                            else:
                                fp += 1
                        else:
                            opt.step()
                            gate.record_anchor(step=step, path=f"anchor-{step}")
                            if is_toxic:
                                fn += 1
                            else:
                                tn += 1
                        adapter.report_diffusers_step({"loss": loss_val}, step=step)
                adapter.finish()

            # Held-out denoising MSE
            g_ev = torch.Generator(device="cpu").manual_seed(seed + 777)
            t_ev = torch.randint(0, 100, (len(x_ev),), generator=g_ev).to(dev)
            eps_ev = torch.randn(x_ev.shape, generator=g_ev).to(dev)
            ab_ev = alpha_bar[t_ev].unsqueeze(-1)
            xt_ev = torch.sqrt(ab_ev) * x_ev + torch.sqrt(1.0 - ab_ev) * eps_ev
            with torch.no_grad():
                ev_mse = float(nn.functional.mse_loss(model(xt_ev, t_ev.float() / 100.0), eps_ev).item())
            if mode == "bare":
                bare_mses.append(ev_mse)
            else:
                wt_mses.append(ev_mse)
                tprs.append(tp / max(1, tp + fn))
                fprs.append(fp / max(1, fp + tn))

    b_m = statistics.mean(bare_mses)
    w_m = statistics.mean(wt_mses)
    return {
        "device": str(dev),
        "seeds": len(seeds),
        "bare_denoising_mse": _mean_std(bare_mses),
        "wetrain_denoising_mse": _mean_std(wt_mses),
        "mse_reduction_pct": round((1.0 - w_m / max(1e-9, b_m)) * 100.0, 2),
        "tpr": round(statistics.mean(tprs), 4),
        "fpr": round(statistics.mean(fprs), 4),
    }


# =============================================================================
# TASK 4: Real Embodied Robotics 6-DoF Action-Chunking Policy via LeRobot Adapter
# =============================================================================
class ActionChunkPolicy(nn.Module):
    def __init__(self, obs_dim: int = 12, chunk_steps: int = 8, act_dim: int = 6) -> None:
        super().__init__()
        self.chunk_steps = chunk_steps
        self.act_dim = act_dim
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, chunk_steps * act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).view(-1, self.chunk_steps, self.act_dim)


def _make_robotics_data(seed: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    w_expert = torch.randn(12, 6, generator=g) * 0.45

    def _sample(n: int) -> tuple[torch.Tensor, torch.Tensor]:
        obs = torch.randn(n, 12, generator=g)
        base_vel = torch.tanh(obs @ w_expert)  # (n, 6)
        # Smooth 8-step action chunk trajectory
        t_grid = torch.linspace(0.2, 1.0, 8).view(1, 8, 1)
        actions = base_vel.unsqueeze(1) * t_grid + 0.03 * torch.randn(n, 8, 6, generator=g)
        return obs.to(dev), actions.to(dev)

    o_tr, a_tr = _sample(1536)
    o_ev, a_ev = _sample(512)
    return o_tr, a_tr, o_ev, a_ev


def run_task4_lerobot_bc(seeds: list[int]) -> dict[str, Any]:
    dev = _device()
    toxic_steps = {16, 17, 18}
    bare_mses, wt_mses, bare_sr, wt_sr, tprs, fprs = [], [], [], [], [], []

    for seed in seeds:
        o_tr, a_tr, o_ev, a_ev = _make_robotics_data(seed, dev)
        torch.manual_seed(seed)
        init_model = ActionChunkPolicy().to(dev)
        init_state = copy.deepcopy(init_model.state_dict())

        for mode in ("bare", "wetrain"):
            model = ActionChunkPolicy().to(dev)
            model.load_state_dict(init_state)
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
            tp = fp = fn = tn = 0

            with tempfile.TemporaryDirectory(prefix=f"wetrain_lerobot_{mode}_") as tmp:
                gate = PreCommitGate(
                    PreCommitGatePolicy(max_loss_ratio=2.5, loss_metric="loss", max_kl=1e9, anchor_interval_steps=1)
                )
                gate.record_anchor(step=0, path="anchor-0")
                exp = (
                    Experiment(f"lerobot-{mode}", artifact_dir=Path(tmp), enable_checkpoints=False)
                    .model("6dof-action-chunk-policy")
                    .optimizer("adamw", learning_rate=3e-3)
                    .goal(primary_metric="loss", direction="min", target=0.01, max_steps=40)
                )
                adapter = build_lerobot_adapter(exp.bridge(), optimizer=opt, pre_commit_gate=gate)

                for step in range(1, 33):
                    opt.zero_grad()
                    idx = ((step - 1) * 128) % len(o_tr)
                    ob = o_tr[idx : idx + 128]
                    ab = a_tr[idx : idx + 128]
                    is_toxic = step in toxic_steps
                    target = -ab * 12.0 if is_toxic else ab
                    loss = nn.functional.mse_loss(model(ob), target)
                    loss.backward()

                    loss_val = float(loss.item())
                    if mode == "bare":
                        opt.step()
                    else:
                        dec = adapter.evaluate_pre_commit({"loss": loss_val}, step=step)
                        if dec is not None and not dec.commit:
                            opt.zero_grad()
                            if is_toxic:
                                tp += 1
                            else:
                                fp += 1
                        else:
                            opt.step()
                            gate.record_anchor(step=step, path=f"anchor-{step}")
                            if is_toxic:
                                fn += 1
                            else:
                                tn += 1
                        adapter.report_lerobot_step({"loss": loss_val}, step=step)
                adapter.finish()

            with torch.no_grad():
                pred = model(o_ev)
                per_ep_err = ((pred - a_ev) ** 2).mean(dim=(1, 2))
                ev_mse = float(per_ep_err.mean().item())
                sr = float((per_ep_err < 0.08).float().mean().item()) * 100.0
            if mode == "bare":
                bare_mses.append(ev_mse)
                bare_sr.append(sr)
            else:
                wt_mses.append(ev_mse)
                wt_sr.append(sr)
                tprs.append(tp / max(1, tp + fn))
                fprs.append(fp / max(1, fp + tn))

    b_m = statistics.mean(bare_mses)
    w_m = statistics.mean(wt_mses)
    return {
        "device": str(dev),
        "seeds": len(seeds),
        "bare_action_mse": _mean_std(bare_mses),
        "wetrain_action_mse": _mean_std(wt_mses),
        "mse_reduction_pct": round((1.0 - w_m / max(1e-9, b_m)) * 100.0, 2),
        "bare_success_rate_pct": _mean_std(bare_sr),
        "wetrain_success_rate_pct": _mean_std(wt_sr),
        "success_gain_pct_pts": round(statistics.mean(wt_sr) - statistics.mean(bare_sr), 2),
        "tpr": round(statistics.mean(tprs), 4),
        "fpr": round(statistics.mean(fprs), 4),
    }


def main() -> int:
    seeds = [42, 123, 2026]
    report = {
        "task1_hf_accelerate_smollm2": run_task1_hf_accelerate_lm(),
        "task2_vision_vit_3seeds": run_task2_vision_vit(seeds),
        "task3_ddpm_diffusion_3seeds": run_task3_ddpm_diffusion(seeds),
        "task4_lerobot_robotics_3seeds": run_task4_lerobot_bc(seeds),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
