from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import ExecutionConfig, TorchExperiment


def build_dataloader() -> DataLoader:
    torch.manual_seed(71)
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    y = (0.75 * x) + 0.15
    return DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)


def main() -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

    result = (
        TorchExperiment("torch-ddp-single-process-demo")
        .artifacts("artifacts")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=build_dataloader(),
            loss_fn=nn.MSELoss(),
            execution=ExecutionConfig(mode="ddp", world_size=1, rank=0),
        )
        .goal(primary_metric="loss", direction="min", target=0.02, max_steps=6)
        .run()
    )

    print(f"status={result.state.status}")
    print(f"final_loss={result.state.metric('loss'):.6f}")
    print(f"distributed_requested={result.state.query('distributed_requested')}")
    print(f"distributed_supported={result.state.query('distributed_supported')}")
    print(f"world_size={result.state.query('world_size')}")
    print(f"rank={result.state.query('rank')}")


if __name__ == "__main__":
    main()
