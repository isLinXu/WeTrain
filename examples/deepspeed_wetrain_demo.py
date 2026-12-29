"""DeepSpeed + WeTrain verification (CPU Stage-0 smoke; Bridge + managed paths).

Architecture notes:
- Managed path: ``TorchRuntimeAdapter`` + ``ExecutionConfig(mode='deepspeed_zero')``
- Bridge path: DeepSpeed engine owns step loop; WeTrain observes via ForeignTrainerAdapter
- This host smoke uses ZeRO stage 0 on CPU. Stage 2/3 + multi-GPU are not claimed here.

Run::

    PYTHONPATH=src python examples/deepspeed_wetrain_demo.py --ab --managed
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import Experiment, InterventionPolicy, MemoryAgent, ReportAgent, StageMachineAgent
from wetrain.core.execution import DeepSpeedZeROConfig, ExecutionConfig
from wetrain.integrations import ForeignTrainerAdapter
from wetrain.torch.torch_adapter import TorchComponents, TorchRuntimeAdapter


def _require_deepspeed() -> None:
    try:
        import deepspeed  # noqa: F401
    except Exception as exc:  # noqa: BLE001
        raise SystemExit("deepspeed is required. Install with: pip install deepspeed") from exc


def _prepare_cpu_deepspeed() -> None:
    """Force DeepSpeed onto CPU accelerator (macOS otherwise prefers MPS)."""
    from deepspeed.accelerator import get_accelerator, set_accelerator
    from deepspeed.accelerator.cpu_accelerator import CPU_Accelerator

    import deepspeed

    current = get_accelerator()
    if current.device_name() != "cpu":
        set_accelerator(CPU_Accelerator())
    ops = getattr(deepspeed, "ops", None)
    compatible_ops = getattr(ops, "__compatible_ops__", None)
    if isinstance(compatible_ops, dict):
        compatible_ops.setdefault("deepspeed_shm_comm", False)


def _ensure_process_group() -> Path | None:
    """Initialize a single-rank gloo process group if needed; return init file path."""
    import torch.distributed as dist

    if dist.is_initialized():
        return None
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29501")
    init_file = tempfile.NamedTemporaryFile(prefix="wetrain-ds-", delete=False)
    init_file.close()
    path = Path(init_file.name)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{path}",
        rank=0,
        world_size=1,
    )
    return path


def _cleanup_process_group(init_file: Path | None) -> None:
    import torch.distributed as dist

    try:
        from deepspeed import comm as ds_comm

        if hasattr(ds_comm, "destroy_process_group"):
            ds_comm.destroy_process_group()
    except Exception:  # noqa: BLE001
        pass
    if dist.is_initialized():
        dist.destroy_process_group()
    if init_file is not None:
        init_file.unlink(missing_ok=True)


def _make_data(n: int = 32, batch_size: int = 4) -> DataLoader:
    x = torch.linspace(-1.0, 1.0, n).unsqueeze(1)
    y = 0.5 * x + 0.1
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


def run_managed(*, root: Path, steps: int, stage: int, lr: float) -> dict[str, Any]:
    _require_deepspeed()
    os.environ.setdefault("LOCAL_RANK", "0")
    torch.manual_seed(0)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    components = TorchComponents(
        model=model,
        optimizer=optimizer,
        dataloader=_make_data(),
        loss_fn=nn.MSELoss(),
        device="cpu",
        execution=ExecutionConfig(
            mode="deepspeed_zero",
            backend="torch",
            world_size=1,
            rank=0,
            deepspeed_zero_config=DeepSpeedZeROConfig(stage=stage),
        ),
    )
    adapter = TorchRuntimeAdapter(components)
    losses: list[float] = []
    for _ in range(steps):
        metrics = adapter.step(None)
        losses.append(float(metrics["metrics"]["loss"]))
    is_ds = adapter._is_deepspeed_model()
    adapter.shutdown()
    return {
        "path": "managed_torch_adapter",
        "stage": stage,
        "deepspeed_wrapped": is_ds,
        "steps": steps,
        "losses": losses,
        "effective": is_ds and len(losses) == steps and all(v > 0 for v in losses),
    }


def run_bridge_arm(
    *,
    name: str,
    root: Path,
    steps: int,
    stage: int,
    lr: float,
    govern: bool,
) -> dict[str, Any]:
    _require_deepspeed()
    import deepspeed

    torch.manual_seed(0)
    arm_root = root / name
    arm_root.mkdir(parents=True, exist_ok=True)

    _prepare_cpu_deepspeed()
    init_file = _ensure_process_group()

    model = nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    zero = DeepSpeedZeROConfig(stage=stage)
    try:
        engine, *_ = deepspeed.initialize(
            model=model,
            optimizer=optimizer,
            config=zero.to_deepspeed_config(),
            dist_init_required=False,
        )
    except Exception:
        _cleanup_process_group(init_file)
        raise

    builder = (
        Experiment(name)
        .artifacts(arm_root)
        .optimizer("adam", learning_rate=lr)
        .goal(primary_metric="loss", direction="min", target=1e-9, max_steps=steps)
        .agent(MemoryAgent())
        .agent(ReportAgent())
    )
    if govern:
        # StageMachine warmup changes LR even while real loss is still improving
        # (AdaptiveLR alone often stays quiet on a fast-descending toy MSE).
        builder = builder.interventions(
            InterventionPolicy.learning_rate(
                max_calls=max(steps * 2, 8),
                cooldown_steps=1,
                min_lr=1e-6,
                max_lr=max(lr * 10.0, 1e-1),
            )
        ).agent(
            StageMachineAgent(
                warmup_steps=max(steps * 2, 8),
                plateau_patience=2,
                recover_patience=2,
                aggressive_factor=0.5,
                cooldown_steps=1,
                target_lr=lr,
                start_lr=max(lr * 0.2, 1e-5),
                min_delta=1e-4,
            )
        )

    opt_for_wetrain = optimizer
    ds_opt = getattr(engine, "optimizer", None)
    if ds_opt is not None and getattr(ds_opt, "param_groups", None) is not None:
        opt_for_wetrain = ds_opt

    adapter = ForeignTrainerAdapter(
        bridge=builder.bridge(),
        optimizer=opt_for_wetrain,
        apply_learning_rate=True,
    )
    initial_lr = float(opt_for_wetrain.param_groups[0]["lr"])
    loss_fn = nn.MSELoss()
    loader = _make_data()
    losses: list[float] = []
    lr_hist: list[float] = [initial_lr]
    data_iter = iter(loader)
    try:
        for step in range(1, steps + 1):
            try:
                batch_x, batch_y = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch_x, batch_y = next(data_iter)
            device = next(engine.parameters()).device
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            pred = engine(batch_x)
            loss = loss_fn(pred, batch_y)
            engine.backward(loss)
            engine.step()
            losses.append(float(loss.detach().cpu()))
            current_lr = float(opt_for_wetrain.param_groups[0]["lr"])
            result = adapter.report_step(
                {"loss": losses[-1]},
                step=step,
                learning_rate=current_lr,
                framework="deepspeed",
            )
            lr_hist.append(float(opt_for_wetrain.param_groups[0]["lr"]))
            if result.should_stop:
                break
        final_lr = float(opt_for_wetrain.param_groups[0]["lr"])
        lr_changed = abs(final_lr - initial_lr) > 1e-12 or any(abs(v - initial_lr) > 1e-12 for v in lr_hist)
        adapter.finish()
        return {
            "name": name,
            "path": "bridge_foreign_adapter",
            "govern": govern,
            "stage": stage,
            "engine": type(engine).__name__,
            "framework": "deepspeed",
            "steps": int(adapter.bridge.state.step),
            "losses": losses,
            "initial_lr": initial_lr,
            "final_lr": final_lr,
            "lr_changed": lr_changed,
            "lr_history": lr_hist,
            "wetrain_status": adapter.bridge.state.status,
            "optimizer_bound": adapter.optimizer is not None,
        }
    finally:
        _cleanup_process_group(init_file)


def _run_bridge_arm_isolated(arm_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Run one bridge arm in a fresh subprocess (avoids macOS DeepSpeed reinit bugs)."""
    repo = str(Path(__file__).resolve().parent.parent)
    env = os.environ.copy()
    env["PYTHONPATH"] = f"src{os.pathsep}{env.get('PYTHONPATH', '')}"
    name = str(arm_kwargs["name"])
    govern = bool(arm_kwargs["govern"])
    arm_flag = "govern" if govern else "baseline"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--bridge-arm",
        arm_flag,
        "--root",
        str(arm_kwargs["root"]),
        "--steps",
        str(arm_kwargs["steps"]),
        "--stage",
        str(arm_kwargs["stage"]),
        "--lr",
        str(arm_kwargs["lr"]),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, cwd=repo, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"bridge arm {name} failed:\n{proc.stderr[-2000:]}\n{proc.stdout[-1000:]}")
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise RuntimeError(f"no JSON from bridge arm {name}:\n{proc.stdout[-1000:]}")
    return json.loads(lines[-1])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("artifacts/deepspeed_verify"))
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--stage", type=int, default=0, choices=[0, 1, 2, 3])
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--ab", action="store_true", help="Bridge A/B: observe-only vs StageMachine LR")
    parser.add_argument("--managed", action="store_true", help="Also run managed TorchRuntimeAdapter path")
    parser.add_argument(
        "--bridge-arm",
        choices=["baseline", "govern", "single"],
        default=None,
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)
    args.root.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "mode": "deepspeed_cpu_smoke",
        "architecture": "bridge(+optional managed)",
        "stage": args.stage,
        "device": "cpu",
        "claim": (
            "DeepSpeed Stage-0 CPU smoke verifies engine wrap + WeTrain observe/optional LR. "
            "Does not claim Stage-2/3 or multi-GPU production readiness."
        ),
    }

    # Internal single-arm entry used by isolated subprocesses.
    if args.bridge_arm is not None:
        govern = args.bridge_arm in {"govern", "single"}
        name = "wetrain_govern" if govern else "baseline_observe"
        if args.bridge_arm == "single" and not govern:
            name = "wetrain_govern"
        arm = run_bridge_arm(
            name=name,
            root=args.root,
            steps=args.steps,
            stage=args.stage,
            lr=args.lr,
            govern=govern if args.bridge_arm != "single" else True,
        )
        print(json.dumps(arm, default=str))
        return 0

    if args.managed:
        summary["managed"] = run_managed(root=args.root, steps=args.steps, stage=args.stage, lr=args.lr)

    run_bridge = args.ab or not args.managed
    isolate = sys.platform == "darwin"

    if args.ab:
        arm_base = {
            "root": str(args.root),
            "steps": args.steps,
            "stage": args.stage,
            "lr": args.lr,
        }
        if isolate:
            baseline = _run_bridge_arm_isolated({**arm_base, "name": "baseline_observe", "govern": False})
            governed = _run_bridge_arm_isolated({**arm_base, "name": "wetrain_govern", "govern": True})
        else:
            baseline = run_bridge_arm(
                name="baseline_observe",
                root=args.root,
                steps=args.steps,
                stage=args.stage,
                lr=args.lr,
                govern=False,
            )
            governed = run_bridge_arm(
                name="wetrain_govern",
                root=args.root,
                steps=args.steps,
                stage=args.stage,
                lr=args.lr,
                govern=True,
            )
        checks = {
            "both_observed": baseline["steps"] >= 1 and governed["steps"] >= 1,
            "engines_are_deepspeed": baseline["engine"] == "DeepSpeedEngine"
            and governed["engine"] == "DeepSpeedEngine",
            "baseline_lr_stable": not baseline["lr_changed"],
            "wetrain_intervened": governed["lr_changed"],
            "optimizer_bound": baseline["optimizer_bound"] and governed["optimizer_bound"],
        }
        summary.update(
            {
                "ab": True,
                "arms": {"baseline_observe": baseline, "wetrain_govern": governed},
                "checks": checks,
                "effective": all(checks.values()),
                "bridge_isolated": isolate,
            }
        )
    elif run_bridge:
        if isolate:
            arm = _run_bridge_arm_isolated(
                {
                    "name": "wetrain_govern",
                    "root": str(args.root),
                    "steps": args.steps,
                    "stage": args.stage,
                    "lr": args.lr,
                    "govern": True,
                }
            )
        else:
            arm = run_bridge_arm(
                name="wetrain_govern",
                root=args.root,
                steps=args.steps,
                stage=args.stage,
                lr=args.lr,
                govern=True,
            )
        summary.update(
            {
                "ab": False,
                "arms": {"wetrain_govern": arm},
                "effective": arm["steps"] >= 1 and arm["engine"] == "DeepSpeedEngine",
                "bridge_isolated": isolate,
            }
        )
    else:
        # managed-only
        summary.update(
            {
                "ab": False,
                "effective": bool(summary.get("managed", {}).get("effective")),
            }
        )

    if args.managed and summary.get("managed"):
        # Require managed success when requested.
        summary["effective"] = bool(summary.get("effective", True)) and bool(summary["managed"]["effective"])

    out = args.root / "deepspeed_summary.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True, default=str), encoding="utf-8")
    print(f"mode={summary['mode']} stage={args.stage} ab={summary.get('ab')} effective={summary.get('effective')}")
    print(f"summary={out}")
    if summary.get("managed"):
        m = summary["managed"]
        print(f"managed: wrapped={m.get('deepspeed_wrapped')} steps={m.get('steps')} effective={m.get('effective')}")
    if summary.get("ab"):
        print(f"checks={summary['checks']}")
        for name, arm in summary["arms"].items():
            print(
                f"  {name}: steps={arm['steps']} engine={arm['engine']} "
                f"lr={arm['initial_lr']:.6g}->{arm['final_lr']:.6g} "
                f"loss0={arm['losses'][0]:.6f}"
            )
    return 0 if summary.get("effective") else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
