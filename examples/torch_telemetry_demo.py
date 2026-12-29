from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import TorchExperiment


def build_dataloader() -> DataLoader:
    torch.manual_seed(43)
    x = torch.linspace(-1.0, 1.0, 64).unsqueeze(1)
    y = (1.3 * x) + 0.15
    return DataLoader(TensorDataset(x, y), batch_size=8, shuffle=False)


def main() -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

    result = (
        TorchExperiment("torch-telemetry-demo")
        .artifacts("artifacts")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=build_dataloader(),
            loss_fn=nn.MSELoss(),
            use_amp=False,
        )
        .goal(primary_metric="loss", direction="min", target=0.02, max_steps=8)
        .run()
    )

    print(f"status={result.state.status}")
    print(f"final_loss={result.state.metric('loss'):.6f}")
    print(f"step_latency_ms={result.state.query('step_latency_ms'):.4f}")
    print(f"throughput_samples_per_sec={result.state.query('throughput_samples_per_sec'):.2f}")
    print(f"model_dtype={result.state.query('model_dtype')}")
    print(f"amp_enabled={result.state.query('amp_enabled')}")


if __name__ == "__main__":
    main()
