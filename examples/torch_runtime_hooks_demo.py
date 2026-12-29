from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from wetrain import TorchExperiment


def build_dataloader() -> DataLoader:
    torch.manual_seed(53)
    x = torch.linspace(-1.0, 1.0, 32).unsqueeze(1)
    y = (0.95 * x) + 0.12
    return DataLoader(TensorDataset(x, y), batch_size=4, shuffle=False)


def main() -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.02)

    result = (
        TorchExperiment("torch-runtime-hooks-demo")
        .artifacts("artifacts")
        .torch(
            model=model,
            optimizer=optimizer,
            dataloader=build_dataloader(),
            loss_fn=nn.MSELoss(),
            use_amp=True,
            use_compile=True,
        )
        .goal(primary_metric="loss", direction="min", target=0.02, max_steps=6)
        .run()
    )

    print(f"status={result.state.status}")
    print(f"amp_requested={result.state.query('amp_requested')}")
    print(f"compile_requested={result.state.query('compile_requested')}")
    print(f"amp_enabled={result.state.query('amp_enabled')}")
    print(f"compile_enabled={result.state.query('compile_enabled')}")
    if result.state.metric("loss") is not None:
        print(f"final_loss={result.state.metric('loss'):.6f}")
    else:
        print(f"final_loss={result.state.metric('loss')}")
    print(f"model_dtype={result.state.query('model_dtype')}")
    if result.state.query("step_latency_ms") is not None:
        print(f"step_latency_ms={result.state.query('step_latency_ms'):.4f}")
    else:
        print(f"step_latency_ms={result.state.query('step_latency_ms')}")
    if result.state.query("exception") is not None:
        print(f"exception={result.state.query('exception')}")


if __name__ == "__main__":
    main()
