from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import ExecutionConfig, TorchExperiment


def build_dataloader() -> DataLoader:
    torch.manual_seed(61)
    x = torch.linspace(-1.0, 1.0, 16).unsqueeze(1)
    y = (0.6 * x) + 0.2
    return DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)


def main() -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

    result = (
        TorchExperiment("torch-execution-config-demo")
        .artifacts("artifacts")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=build_dataloader(),
            loss_fn=nn.MSELoss(),
            execution=ExecutionConfig(mode="ddp", world_size=2, rank=0),
        )
        .goal(primary_metric="loss", direction="min", target=0.02, max_steps=4)
        .run()
    )

    print(f"status={result.state.status}")
    print(f"distributed_requested={result.state.query('distributed_requested')}")
    print(f"distributed_supported={result.state.query('distributed_supported')}")
    print(f"world_size={result.state.query('world_size')}")
    print(f"rank={result.state.query('rank')}")
    print(f"execution_warning={result.state.query('execution_warning')}")


if __name__ == "__main__":
    main()
