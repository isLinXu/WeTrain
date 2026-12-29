"""Compare clean, corrupted and protected Lightning fits on CPU.

Run `python examples/protect_lightning.py` with PyTorch, Lightning and WeTrain
installed. Each run uses ten batches, accumulated in pairs.
"""

from __future__ import annotations

from importlib.util import find_spec
from math import isfinite
from typing import Any

import torch
from torch.utils.data import DataLoader, TensorDataset

import wetrain

if find_spec("pytorch_lightning"):
    import pytorch_lightning as pl
elif find_spec("lightning"):
    import lightning.pytorch as pl
else:
    raise SystemExit('Install Lightning with python -m pip install -e ".[lightning]"')


FAULT_STEP = 2


def build_training(*, inject_fault: bool = True, rollback: bool = False, lightning=pl):
    class Regressor(lightning.LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))

        def training_step(self, batch, batch_idx):
            x, y = batch
            return (self.weight * x - y).square().mean()

        def on_before_optimizer_step(self, optimizer):
            # Lightning calls this once per accumulated update. Step 1 has finished.
            if inject_fault and not rollback and self.global_step + 1 == FAULT_STEP:
                self.weight.grad.fill_(float("nan"))

        def configure_optimizers(self):
            optimizer = torch.optim.AdamW(self.parameters(), lr=0.1)
            if inject_fault and rollback:
                optimizer.register_step_post_hook(self.corrupt_moment)
            return optimizer

        def corrupt_moment(self, optimizer, args, kwargs):
            # Rollback rewinds AdamW's step, while Lightning counts each attempt.
            if self.global_step + 1 == FAULT_STEP:
                optimizer.state[self.weight]["exp_avg"].fill_(float("inf"))

    x = torch.tensor([-1.0, 1.0] * 10)
    loader = DataLoader(TensorDataset(x, 2 * x), batch_size=2)
    trainer = lightning.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        accumulate_grad_batches=2,
        gradient_clip_val=0.0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )
    return trainer, Regressor(), loader


def _compare(*, rollback: bool) -> dict[str, Any]:
    result: dict[str, Any] = {"framework": "lightning", "fault_step": FAULT_STEP}
    for arm in ("clean", "baseline", "protected"):
        trainer, model, batches = build_training(inject_fault=arm != "clean", rollback=rollback)
        if arm == "protected":
            with wetrain.protect(
                trainer, max_grad_norm=10.0, lr_factor=0.5, recovery_steps=2, rollback=rollback
            ) as guard:
                trainer.fit(model, train_dataloaders=batches)
            result["guard"] = guard.summary()
        else:
            trainer.fit(model, train_dataloaders=batches)

        # Lightning counts attempts. AdamW only advances on committed updates.
        state = trainer.optimizers[0].state[model.weight]
        result[arm] = {
            "batches": len(batches),
            "global_step": trainer.global_step,
            "optimizer_steps": int(state["step"]),
            "finite_weights": isfinite(model.weight.item()),
            "finite_optimizer": all(torch.isfinite(v).all().item() for v in state.values() if torch.is_tensor(v)),
        }
    return result


def run() -> dict[str, Any]:
    """Inject a NaN gradient before Lightning's second optimizer attempt."""
    return _compare(rollback=False)


def run_rollback() -> dict[str, Any]:
    """Corrupt AdamW's first moment after the second update in both fault runs."""
    return _compare(rollback=True)


def display(result: dict[str, Any], fault: str = "NaN gradient") -> None:
    print(f"Lightning | {fault} at step {result['fault_step']} in both fault runs")
    print("Run          Batches   Trainer steps   AdamW steps   Weights finite   AdamW state finite")
    for name in ("clean", "baseline", "protected"):
        row = result[name]
        print(
            f"{name:<13}{row['batches']:<10}{row['global_step']:<16}{row['optimizer_steps']:<14}"
            f"{str(row['finite_weights']):<17}{row['finite_optimizer']}"
        )
    history = result["guard"]["history"]
    for event in history:
        if event["status"] != "committed":
            print(f"Step {event['step']} {event['status']} ({event['reason']})")
    print("LR scale after fault", [event["lr_scale"] for event in history if event["step"] > FAULT_STEP])


if __name__ == "__main__":
    display(run())
    print()
    display(run_rollback(), "Inf in AdamW exp_avg (rollback=True for protected)")
