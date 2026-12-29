#!/usr/bin/env python3
"""Real Apple Silicon Metal GPU (MLX) end-to-end verification of WeTrain Control Plane.

Runs a real ``mlx.nn`` miniature causal Transformer + LoRA adapter with
``mlx.optimizers.AdamW`` directly on the local Apple Silicon Metal GPU (zero cloud
API keys, zero network cost), comparing:
- **Arm A (Bare MLX)**: unguarded aggressive update + injected corrupted batch spike.
- **Arm B (WeTrain Governed MLX)**: ``MLXLMControlAdapter`` + ``PreCommitGate`` +
  in-memory Ping-Pong safe weights rollback + ``KLDivergenceGuard(metric="grad_norm")``
  + ``FlightRecorder`` + zero-GPU ``FlightReplayer`` HTML/SVG report.

Run::

    PYTHONPATH=src python examples/mlx_lm_wetrain_demo.py
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from time import perf_counter
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_unflatten

from wetrain import InterventionPolicy, KLDivergenceGuard
from wetrain.core.experiment import Experiment
from wetrain.governance import (
    FlightRecorder,
    FlightReplayer,
    PreCommitGate,
    PreCommitGatePolicy,
)
from wetrain.integrations import build_mlx_lm_adapter


class TinyLoRALM(nn.Module):
    """Compact causal LM with LoRA projection running natively on Apple Metal GPU."""

    def __init__(self, vocab_size: int = 128, dim: int = 64, lora_rank: int = 8) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, dim)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.lora_a = nn.Linear(dim, lora_rank, bias=False)
        self.lora_b = nn.Linear(lora_rank, dim, bias=False)
        self.head = nn.Linear(dim, vocab_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.embed(x)
        h = nn.gelu(self.proj(h) + self.lora_b(self.lora_a(h)))
        return self.head(h)


def _global_grad_norm(grads: Any) -> float:
    leaves = [g for _, g in tree_flatten(grads)]
    total_sq = sum(float(mx.sum(g * g).item()) for g in leaves)
    return float(total_sq**0.5)


def _snapshot_weights(model: nn.Module) -> dict[str, mx.array]:
    return {k: mx.array(v) for k, v in tree_flatten(model.parameters())}


def _restore_weights(model: nn.Module, snap: dict[str, mx.array]) -> None:
    model.update(tree_unflatten(list(snap.items())))
    mx.eval(model.parameters())


def _run_mlx_arm(*, governed: bool, steps: int = 12, root: Path) -> dict[str, Any]:
    mx.random.seed(42)
    model = TinyLoRALM(vocab_size=128, dim=64, lora_rank=8)
    mx.eval(model.parameters())

    initial_lr = 3e-2
    optimizer = optim.AdamW(learning_rate=initial_lr)

    # Fixed synthetic sequence dataset (tokens -> next token)
    x_clean = mx.random.randint(0, 128, shape=(16, 32))
    y_clean = mx.roll(x_clean, shift=-1, axis=1)

    def _loss_fn(m: TinyLoRALM, x: mx.array, y: mx.array, scale: float) -> mx.array:
        logits = m(x)
        return scale * mx.mean(nn.losses.cross_entropy(logits, y))

    loss_and_grad = nn.value_and_grad(model, _loss_fn)

    gate = PreCommitGate(
        PreCommitGatePolicy(
            max_grad_norm=8.0,
            grad_norm_metric="grad_norm",
            max_loss_ratio=3.0,
            loss_metric="loss",
            anchor_interval_steps=1,
            rollback_after_consecutive_rejects=1,
        )
    )
    anchors: dict[str, dict[str, mx.array]] = {"mlx://step-0": _snapshot_weights(model)}
    gate.record_anchor(step=0, path="mlx://step-0")

    exp = (
        Experiment(
            "mlx-governed" if governed else "mlx-bare",
            artifact_dir=root / ("gov" if governed else "bare"),
            enable_checkpoints=False,
        )
        .model("tiny-lora-lm-mlx", device=str(mx.default_device()))
        .optimizer("adamw", learning_rate=initial_lr)
        .goal(primary_metric="loss", direction="min", target=0.0, max_steps=steps + 5)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=4,
                cooldown_steps=0,
                min_lr=2e-3,
                max_lr=5e-2,
            )
        )
        .agent(
            KLDivergenceGuard(
                max_kl=8.0,
                metric="grad_norm",
                reduce_factor=0.5,
                min_lr=2e-3,
                cooldown_steps=0,
            )
        )
    )
    adapter = build_mlx_lm_adapter(
        exp.bridge(),
        optimizer=optimizer,
        apply_learning_rate=governed,
        pre_commit_gate=gate if governed else None,
    )
    flight_path = root / f"mlx_{'gov' if governed else 'bare'}.wtflight.jsonl"
    recorder = FlightRecorder(flight_path)

    t0 = perf_counter()
    history: list[dict[str, Any]] = []
    rejected_steps: list[int] = []

    for step in range(1, steps + 1):
        # Inject an acute corrupted-batch gradient explosion at step 6!
        loss_scale = 250.0 if step == 6 else 1.0
        loss_arr, grads = loss_and_grad(model, x_clean, y_clean, loss_scale)
        mx.eval(loss_arr, grads)
        loss_val = float(loss_arr.item())
        gn_val = _global_grad_norm(grads)
        lr_before = float(adapter.current_lr or initial_lr)

        raw_metrics = {"train_loss": loss_val, "grad_norm": gn_val, "learning_rate": lr_before}
        decision = adapter.evaluate_pre_commit(raw_metrics, step=step)

        if governed:
            if decision.commit:
                if decision.should_save_anchor:
                    path = f"mlx://pre-step-{step}"
                    anchors[path] = _snapshot_weights(model)
                    gate.record_anchor(step=step - 1, path=path)
                optimizer.update(model, grads)
                mx.eval(model.parameters(), optimizer.state)
            else:
                rejected_steps.append(step)
                if decision.should_rollback and decision.safe_anchor_path in anchors:
                    _restore_weights(model, anchors[decision.safe_anchor_path])
                    gate.reset_reject_streak()
        else:
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state)

        adapter.report_mlx_step(raw_metrics, step=step)
        lr_after = float(adapter.current_lr or initial_lr)
        recorder.record(step=step, learning_rate=lr_after, metrics={"loss": loss_val, "grad_norm": gn_val}, decision=decision)
        history.append(
            {
                "step": step,
                "loss": round(loss_val, 4),
                "grad_norm": round(gn_val, 4),
                "lr_before": round(lr_before, 6),
                "lr_after": round(lr_after, 6),
                "committed": decision.commit if governed else True,
            }
        )

    # Evaluate clean loss after final step.
    final_clean_loss = float(_loss_fn(model, x_clean, y_clean, 1.0).item())
    elapsed_ms = (perf_counter() - t0) * 1000.0
    adapter.finish()

    replay_html_bytes = 0
    if governed:
        rep = FlightReplayer().replay(
            flight_path,
            candidate_policy=PreCommitGatePolicy(max_grad_norm=8.0, grad_norm_metric="grad_norm"),
        )
        html_file = rep.export_html(root / "mlx_replay.html")
        replay_html_bytes = len(html_file.read_text(encoding="utf-8"))

    return {
        "arm": "wetrain-governed-mlx" if governed else "bare-mlx",
        "device": str(mx.default_device()),
        "mlx_version": str(mx.__version__),
        "final_clean_loss": round(final_clean_loss, 4),
        "step_7_post_spike_loss": history[6]["loss"],
        "rejected_steps": rejected_steps,
        "final_lr": history[-1]["lr_after"],
        "elapsed_ms": round(elapsed_ms, 2),
        "replay_html_bytes": replay_html_bytes,
        "history": history,
    }


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="wetrain_mlx_live_") as tmp:
        root = Path(tmp)
        bare = _run_mlx_arm(governed=False, steps=12, root=root)
        gov = _run_mlx_arm(governed=True, steps=12, root=root)
    summary = {
        "hardware": f"Apple Silicon Metal ({bare['device']})",
        "mlx_version": bare["mlx_version"],
        "bare_final_clean_loss": bare["final_clean_loss"],
        "governed_final_clean_loss": gov["final_clean_loss"],
        "bare_step_7_post_spike_loss": bare["step_7_post_spike_loss"],
        "governed_step_7_post_spike_loss": gov["step_7_post_spike_loss"],
        "governed_rejected_steps": gov["rejected_steps"],
        "governed_final_lr": gov["final_lr"],
        "governed_elapsed_ms": gov["elapsed_ms"],
        "replay_html_bytes": gov["replay_html_bytes"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
