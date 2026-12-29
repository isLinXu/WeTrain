#!/usr/bin/env python3
"""L4 Outer-Loop AutoTrain + ExperimentMemory for PyTRIO Post-Training.

Combines WeTrain's full 4-layer control stack on PyTRIO:
- **Outer loop**: ``run_foreign_autotrain`` (``AutoResearchLoop``) automatically
  sweeps candidate preference objectives & hyperparameters (``ln_kl_dpo``,
  ``simpo``, ``ipo``, ``cpo``, ``dpo_beta``, ``kl_coef``) and selects the winner.
- **Inner loop**: ``PyTRIOControlAdapter`` + ``KLDivergenceGuard`` +
  ``InterventionPolicy`` governs per-step ``AdamParams`` LR inside each trial.
- **Cross-run memory**: every trial writes structured outcomes into a shared
  ``ExperimentMemory`` JSONL store so future runs can query historical winners.

Offline simulated run (zero API key required):
    PYTHONPATH=src python examples/pytrio_autotrain_demo.py

Real PyTRIO Qwen/Qwen3.5-4B run + SwanLab cloud upload:
    PYTRIO_API_KEY=... SWANLAB_API_KEY=... PYTHONPATH=src \
      python examples/pytrio_autotrain_demo.py --real --steps 2 --batch-pairs 2 \
      --trials ln_kl_dpo,simpo --swanlab-mode cloud
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from wetrain import (
    Experiment,
    ExperimentMemory,
    InterventionPolicy,
    KLDivergenceGuard,
    MemoryAgent,
)
from wetrain.integrations import (
    ForeignTrialConfig,
    build_pytrio_adapter,
    run_foreign_autotrain,
)
from wetrain.memory import MemoryRecord

DEFAULT_TRIALS: dict[str, ForeignTrialConfig] = {
    "ln_kl_dpo": ForeignTrialConfig(
        name="ln_kl_dpo",
        params={"objective": "ln_kl_dpo", "dpo_beta": 0.1, "kl_coef": 0.05, "learning_rate": 5e-5},
        rationale="Length-normalized DPO with Schulman k3 KL regularization",
    ),
    "simpo": ForeignTrialConfig(
        name="simpo",
        params={"objective": "simpo", "dpo_beta": 2.0, "simpo_gamma": 0.5, "kl_coef": 0.0, "learning_rate": 5e-5},
        rationale="Reference-free SimPO with target reward margin gamma=0.5",
    ),
    "ipo": ForeignTrialConfig(
        name="ipo",
        params={"objective": "ipo", "dpo_beta": 0.2, "kl_coef": 0.02, "learning_rate": 5e-5},
        rationale="Quadratic IPO regularization to resist preference overfitting",
    ),
    "cpo": ForeignTrialConfig(
        name="cpo",
        params={"objective": "cpo", "dpo_beta": 0.5, "cpo_sft_weight": 1.0, "kl_coef": 0.0, "learning_rate": 5e-5},
        rationale="Reference-free CPO with chosen SFT NLL anchor",
    ),
}


def _run_simulated_trial(
    params: Mapping[str, Any],
    *,
    root: Path,
    steps: int,
    memory: ExperimentMemory,
) -> dict[str, Any]:
    """Deterministic local trial exercising PyTRIOControlAdapter + KLDivergenceGuard + MemoryAgent."""
    objective = str(params["objective"])
    beta = float(params.get("dpo_beta", 0.1))
    kl_coef = float(params.get("kl_coef", 0.05))
    lr = float(params.get("learning_rate", 5e-5))

    exp = (
        Experiment(f"sim-{objective}", artifact_dir=root / "trials", enable_checkpoints=False)
        .model("sim-qwen35-4b-lora", objective=objective)
        .optimizer("adamw", learning_rate=lr)
        .goal(primary_metric="dpo/margin", direction="max", target=2.0, max_steps=steps)
        .interventions(InterventionPolicy.learning_rate(max_calls=8, cooldown_steps=0, min_lr=5e-6, max_lr=5e-4))
        .agent(KLDivergenceGuard(max_kl=0.25, metric="dpo/kl_penalty", reduce_factor=0.5, min_lr=5e-6, cooldown_steps=0))
        .agent(MemoryAgent())
    )
    adapter = build_pytrio_adapter(exp.bridge(), learning_rate=lr, grad_clip_norm=1.0)

    # Deterministic per-objective synthetic dynamics reflecting real preference trade-offs.
    base_gain = {"ln_kl_dpo": 0.18, "simpo": 0.42, "ipo": 0.12, "cpo": 0.28}.get(objective, 0.15)
    margin = 0.0
    kl_val = 0.0
    loss_val = 0.7
    for step in range(1, steps + 1):
        cur_lr = float(adapter.current_adam_params().learning_rate)
        step_scale = cur_lr / 5e-5
        margin += base_gain * (0.5 + 0.25 * min(beta, 2.0)) * step_scale / steps
        kl_val = 0.0 if kl_coef == 0.0 and objective in {"simpo", "cpo"} else 0.08 * step * step_scale
        loss_val = max(0.05, 0.72 - 0.35 * margin + kl_coef * kl_val)
        res = adapter.report_pytrio_step(
            {"metrics": {"dpo/loss": loss_val, "dpo/margin": margin, "dpo/kl_penalty": kl_val, "dpo/accuracy": 1.0}},
            step=step,
        )
        if res.should_stop:
            break

    interventions = dict(adapter.bridge.intervention_tracker.counts)
    adapter.finish()

    memory.append(
        MemoryRecord(
            experiment=f"pytrio-autotrain-{objective}",
            step=steps,
            metrics={"dpo/margin": round(margin, 5), "dpo/loss": round(loss_val, 5), "dpo/kl_penalty": round(kl_val, 5)},
            optimization={"learning_rate": float(adapter.adam_params.learning_rate)},
            representation={},
            runtime={"status": "completed"},
            data={},
            diagnostics={"interventions": interventions, "hyperparameters": dict(params)},
            graph={},
            tags={"objective": objective, "mode": "simulated"},
        )
    )
    return {
        "status": "completed",
        "metrics": {"dpo/margin": round(margin, 5), "dpo/loss": round(loss_val, 5), "dpo/kl_penalty": round(kl_val, 5)},
        "interventions": interventions,
    }


def _run_real_trial(
    params: Mapping[str, Any],
    *,
    root: Path,
    base_model: str,
    lora_rank: int,
    steps: int,
    batch_pairs: int,
    swanlab_mode: str,
    swanlab_project: str,
    memory: ExperimentMemory,
) -> dict[str, Any]:
    """Run one real PyTRIO Qwen/Qwen3.5-4B trial via ``examples/pytrio_dpo/train_dpo_custom.py``."""
    examples_dir = Path(__file__).resolve().parent
    if str(examples_dir) not in sys.path:
        sys.path.insert(0, str(examples_dir))
    from pytrio_dpo.train_dpo_custom import CustomDPOConfig, run_live_dpo

    objective = str(params["objective"])
    beta = float(params.get("dpo_beta", 0.1))
    kl_coef = float(params.get("kl_coef", 0.05))
    simpo_gamma = float(params.get("simpo_gamma", 0.5))
    cpo_sft_weight = float(params.get("cpo_sft_weight", 1.0))
    lr = float(params.get("learning_rate", 5e-5))

    cfg = CustomDPOConfig(
        base_model=base_model,
        lora_rank=lora_rank,
        objective=objective,
        steps=steps,
        batch_pairs=batch_pairs,
        dpo_beta=beta,
        kl_coef=kl_coef,
        simpo_gamma=simpo_gamma,
        cpo_sft_weight=cpo_sft_weight,
        learning_rate=lr,
        min_lr=5e-6,
        warmup_steps=1,
        grad_clip_norm=1.0,
        seed=42,
        dataset_jsonl=None,
        artifact_dir=root / "trials" / objective,
        swanlab_mode=swanlab_mode,
        swanlab_project=swanlab_project,
        swanlab_experiment_name=f"autotrain-{objective}-b{beta}-kl{kl_coef}",
        smoke_test_only=False,
    )
    summary = run_live_dpo(cfg)
    last_metrics = dict(summary["history"][-1]["metrics"])
    swanlab_url = summary.get("swanlab_url")

    memory.append(
        MemoryRecord(
            experiment=cfg.swanlab_experiment_name,
            step=steps,
            metrics={
                "dpo/margin": float(last_metrics.get("dpo/margin", 0.0)),
                "dpo/loss": float(last_metrics.get("dpo/loss", 0.0)),
                "dpo/kl_penalty": float(last_metrics.get("dpo/kl_penalty", 0.0)),
                "dpo/accuracy": float(last_metrics.get("dpo/accuracy", 0.0)),
            },
            optimization={"learning_rate": lr},
            representation={},
            runtime={"status": "completed"},
            data={},
            diagnostics={
                "swanlab_url": swanlab_url,
                "interventions": summary.get("interventions", {}),
                "hyperparameters": dict(params),
            },
            graph={},
            tags={"objective": objective, "mode": "real"},
        )
    )
    return {
        "status": "completed",
        "metrics": last_metrics,
        "swanlab_url": swanlab_url,
        "interventions": summary.get("interventions", {}),
    }


def run_pytrio_autotrain(
    *,
    root: Path,
    trial_names: list[str],
    primary_metric: str = "dpo/margin",
    direction: str = "max",
    steps: int = 3,
    batch_pairs: int = 2,
    real: bool = False,
    base_model: str = "Qwen/Qwen3.5-4B",
    lora_rank: int = 8,
    swanlab_mode: str = "disabled",
    swanlab_project: str = "wetrain-pytrio-autotrain",
) -> dict[str, Any]:
    trials = [DEFAULT_TRIALS[name] for name in trial_names]
    memory_path = root / "memory" / "records.jsonl"
    memory = ExperimentMemory(memory_path)

    def _launch(params: Mapping[str, Any]) -> dict[str, Any]:
        if real:
            return _run_real_trial(
                params,
                root=root,
                base_model=base_model,
                lora_rank=lora_rank,
                steps=steps,
                batch_pairs=batch_pairs,
                swanlab_mode=swanlab_mode,
                swanlab_project=swanlab_project,
                memory=memory,
            )
        return _run_simulated_trial(params, root=root, steps=steps, memory=memory)

    report = run_foreign_autotrain(
        question=f"Select best PyTRIO preference optimization objective for {primary_metric} ({direction})",
        trials=trials,
        launch=_launch,
        primary_metric=primary_metric,
        direction=direction,
        max_rounds=1,
        name="pytrio-autotrain",
    )

    best = report.best_run
    memory.flush()
    saved_records = memory.records()
    return {
        "mode": "real" if real else "simulated",
        "primary_metric": primary_metric,
        "direction": direction,
        "trials_run": len(report.runs),
        "memory_records": len(saved_records),
        "memory_path": str(memory_path),
        "winner": (
            {
                "proposal_id": best.proposal_id,
                "metric": best.metric,
                "variant": dict(best.variant),
            }
            if best is not None
            else None
        ),
        "outcomes": [
            {
                "proposal_id": r.proposal_id,
                "status": r.status,
                "metric": r.metric,
                "variant": dict(r.variant),
            }
            for r in report.runs
        ],
        "memory_notes": [
            {
                "experiment": r.get("experiment"),
                "metrics": r.get("metrics"),
                "diagnostics": r.get("diagnostics"),
            }
            for r in saved_records
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="WeTrain AutoTrain + ExperimentMemory over PyTRIO trials")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--trials", default="ln_kl_dpo,simpo,ipo,cpo")
    parser.add_argument("--primary-metric", default="dpo/margin")
    parser.add_argument("--direction", choices=("max", "min"), default="max")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-pairs", type=int, default=2)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--base-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--swanlab-mode", choices=("cloud", "local", "disabled"), default="cloud")
    parser.add_argument("--swanlab-project", default="wetrain-pytrio-autotrain")
    args = parser.parse_args()

    trial_names = [t.strip() for t in args.trials.split(",") if t.strip()]
    for name in trial_names:
        if name not in DEFAULT_TRIALS:
            raise ValueError(f"Unknown trial {name!r}; choose from {sorted(DEFAULT_TRIALS)}")

    if args.root is not None:
        summary = run_pytrio_autotrain(
            root=args.root,
            trial_names=trial_names,
            primary_metric=args.primary_metric,
            direction=args.direction,
            steps=args.steps,
            batch_pairs=args.batch_pairs,
            real=args.real,
            base_model=args.base_model,
            lora_rank=args.lora_rank,
            swanlab_mode=args.swanlab_mode if args.real else "disabled",
            swanlab_project=args.swanlab_project,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    with tempfile.TemporaryDirectory(prefix="wetrain-pytrio-autotrain-") as tmp:
        summary = run_pytrio_autotrain(
            root=Path(tmp),
            trial_names=trial_names,
            primary_metric=args.primary_metric,
            direction=args.direction,
            steps=args.steps,
            batch_pairs=args.batch_pairs,
            real=args.real,
            base_model=args.base_model,
            lora_rank=args.lora_rank,
            swanlab_mode=args.swanlab_mode if args.real else "disabled",
            swanlab_project=args.swanlab_project,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
