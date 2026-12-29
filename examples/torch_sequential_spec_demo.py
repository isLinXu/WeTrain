from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import TorchExperiment, run_spec


def build_dataloader() -> DataLoader:
    torch.manual_seed(111)
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    y = (1.3 * x) + 0.2
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def main() -> None:
    model = nn.Sequential(nn.Linear(1, 4), nn.ReLU(), nn.Linear(4, 1))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.04)
    exp = (
        TorchExperiment("torch-sequential-spec-demo")
        .artifacts("artifacts")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=build_dataloader(),
            loss_fn=nn.MSELoss(),
        )
        .goal(primary_metric="loss", direction="min", target=0.1, max_steps=12)
    )

    spec = exp.export_execution_spec()
    result = run_spec(spec)
    print(f"model_type={spec.model.module_type}")
    print(f"children={[child.module_type for child in spec.model.children]}")
    print(f"status={result.state.status}")
    print(f"loss={result.state.metric('loss'):.6f}")


if __name__ == "__main__":
    main()
