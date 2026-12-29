"""Observe a real CPU Lightning fit with six batches and three SGD updates.

Install with `python -m pip install -e ".[lightning]"` and run this file.
All data is generated locally.
"""

from __future__ import annotations

from importlib.util import find_spec

if find_spec("pytorch_lightning"):
    import pytorch_lightning as pl
elif find_spec("lightning"):
    import lightning.pytorch as pl
else:
    raise SystemExit('Install Lightning with python -m pip install -e ".[lightning]"')

import torch
from torch.utils.data import DataLoader, TensorDataset

import wetrain


class Regressor(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def training_step(self, batch, batch_idx):
        x, y = batch
        loss = (self.weight * x - y).square().mean()
        self.log("loss", loss, on_step=True, on_epoch=False)
        return loss

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.25)


def build_training() -> tuple[pl.Trainer, Regressor, DataLoader]:
    x = torch.tensor([-1.0, 1.0] * 6)
    loader = DataLoader(TensorDataset(x, 2 * x), batch_size=2)
    trainer = pl.Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        accumulate_grad_batches=2,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
    )
    return trainer, Regressor(), loader


def run() -> dict[str, float | int | str]:
    trainer, model, loader = build_training()
    with wetrain.attach(trainer) as monitor:
        trainer.fit(model, train_dataloaders=loader)
        return {
            "framework": monitor.framework,
            "batches": len(loader),
            "steps": monitor.steps,
            "trainer_steps": trainer.global_step,
            "loss": monitor.last_metrics["loss"],
            "weight": model.weight.item(),
        }


if __name__ == "__main__":
    print(run())
