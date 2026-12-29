from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import ExecutionConfig, TorchExperiment, run_distributed_spec


def build_dataloader() -> DataLoader:
    torch.manual_seed(101)
    x = torch.linspace(-1.0, 1.0, 24).unsqueeze(1)
    y = (0.65 * x) + 0.12
    return DataLoader(TensorDataset(x, y), batch_size=6, shuffle=False)


def main() -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
    exp = (
        TorchExperiment("torch-distributed-spec-demo")
        .artifacts("artifacts")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=build_dataloader(),
            loss_fn=nn.MSELoss(),
            execution=ExecutionConfig(mode="ddp", world_size=2, rank=0),
        )
        .goal(primary_metric="loss", direction="min", target=0.02, max_steps=6)
    )

    result = run_distributed_spec(exp.export_execution_spec())
    print(f"success={result.success}")
    print(f"loss_mean={result.metric('loss')['mean']:.6f}")
    for rank_result in result.completed_ranks:
        print(
            f"rank={rank_result.rank} "
            f"status={rank_result.status} "
            f"loss={rank_result.state.get('metrics', {}).get('loss')}"
        )


if __name__ == "__main__":
    main()
