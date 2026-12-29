# WeTrain Tutorial

> A hands-on guide to getting started with WeTrain — the Agent-native Training OS.

---

## Getting Started (5-Minute Quick Start)

### 1. Install WeTrain from the repository root

```bash
python -m pip install -e .
```

To start from a fresh clone with development dependencies, run

```bash
git clone https://github.com/isLinXu/WeTrain.git
cd WeTrain
pip install -e ".[dev]"
```

### 2. Run Your First Experiment

Create a file named `first_exp.py`:

```python
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from wetrain import TorchExperiment, AdaptiveLRAgent

# Synthetic data
inputs = torch.randn(200, 10)
targets = torch.randint(0, 2, (200,))
dataset = TensorDataset(inputs, targets)
dataloader = DataLoader(dataset, batch_size=16)

# Model & optimizer
model = nn.Sequential(
    nn.Linear(10, 32),
    nn.ReLU(),
    nn.Linear(32, 2),
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = nn.CrossEntropyLoss()

# Build experiment
exp = TorchExperiment("quick-start")
exp.torch(
    model=model,
    optimizer=optimizer,
    dataloader=dataloader,
    loss_fn=loss_fn,
    device="cpu",
)
exp.goal(max_steps=50, primary_metric="loss")
exp.agent(AdaptiveLRAgent(patience=5, reduce_factor=0.5))

# Run
result = exp.run()
print(f"Final loss: {result.state.metric('loss')}")
print(f"Best metric: {result.state.best_metric}")
```

Run it:

```bash
python first_exp.py
```

You should see training progress, agent decisions, and a final summary.

### 3. Inspect the Dashboard

After the run, check the artifact directory:

```bash
ls artifacts/quick-start/dashboard/
# dashboard.json  dashboard.html
```

Open `dashboard.html` in your browser to visualize metrics, events, and graph state.

---

## Writing Your First Agent

Agents are the heart of WeTrain. They observe training state, make decisions, and apply mutations.

### Step 1: Subclass `BaseAgent`

Create `my_agent.py`:

```python
from wetrain import BaseAgent, AgentDecision, TrainingState, Graph, MutationProvider

class PrintLossAgent(BaseAgent):
    """A simple agent that prints the loss every 10 steps."""

    name = "print-loss-agent"

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        if state.step % 10 == 0:
            loss = state.metric("loss")
            if loss is not None:
                print(f"[Step {state.step}] Loss: {loss:.4f}")
        return None  # No mutation needed

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        pass  # No-op since we never return a decision
```

### Step 2: Attach It to an Experiment

```python
from wetrain import TorchExperiment
from my_agent import PrintLossAgent

exp = TorchExperiment("agent-demo")
# ... configure torch components ...
exp.agent(PrintLossAgent())
exp.run()
```

### Step 3: Make It Mutate State

Let's upgrade the agent to reduce learning rate when loss spikes:

```python
class LossSpikeAgent(BaseAgent):
    """Reduce LR by 50% when loss increases by more than 20%."""

    name = "loss-spike-agent"

    def __init__(self, spike_threshold: float = 1.2) -> None:
        self.spike_threshold = spike_threshold
        self._last_loss: float | None = None

    def observe(self, state: TrainingState) -> None:
        loss = state.metric("loss")
        if loss is not None:
            self._last_loss = float(loss)

    def decide(self, graph: Graph, state: TrainingState) -> AgentDecision | None:
        current_loss = state.metric("loss")
        if current_loss is None or self._last_loss is None:
            return None
        if current_loss > self._last_loss * self.spike_threshold:
            current_lr = state.learning_rate or 0.01
            return AgentDecision(
                action="adjust_learning_rate",
                reason=f"loss spiked {current_loss:.4f} > {self._last_loss * self.spike_threshold:.4f}",
                payload={"learning_rate": current_lr * 0.5},
            )
        return None

    def apply(self, graph: Graph, mutations: MutationProvider, decision: AgentDecision) -> None:
        mutations.set_learning_rate(decision.payload["learning_rate"])
```

### Step 4: Compose Multiple Agents

Use `CompositeAgent` for priority-based composition:

```python
from wetrain import CompositeAgent, GradientHealthAgent, EarlyStoppingAgent

safety_stack = CompositeAgent([
    GradientHealthAgent(max_gradient_norm=10.0),
    EarlyStoppingAgent(patience=10),
])

exp.agent(safety_stack)
exp.run()
```

Use `ChainedAgent` when agents operate on disjoint resources:

```python
from wetrain import ChainedAgent, AdaptiveLRAgent, MemoryAgent

lr_and_memory = ChainedAgent([
    AdaptiveLRAgent(patience=5),
    MemoryAgent(),
])

exp.agent(lr_and_memory)
```

---

## Distributed Training

WeTrain supports DDP, FSDP, and DeepSpeed ZeRO out of the box.

### DDP (Distributed Data Parallel)

```python
from wetrain import TorchExperiment, ExecutionConfig

exp = TorchExperiment("ddp-demo")
exp.torch(
    model=model,
    optimizer=optimizer,
    dataloader=dataloader,
    loss_fn=loss_fn,
    device="cuda",
    execution=ExecutionConfig(mode="ddp", world_size=4, ddp_backend="nccl"),
)
exp.run()
```

Launch with `torchrun`:

```bash
torchrun --nproc_per_node=4 first_exp.py
```

**Key points**

- WeTrain automatically wraps the model with `DistributedDataParallel`.
- Metrics are all-reduced across ranks when `sync_metrics=True` (default).
- The dataloader sampler is automatically set to `DistributedSampler`.

### FSDP (Fully Sharded Data Parallel)

```python
from wetrain import TorchExperiment, ExecutionConfig, FSDPConfig

exp = TorchExperiment("fsdp-demo")
exp.torch(
    model=model,
    optimizer=optimizer,
    dataloader=dataloader,
    loss_fn=loss_fn,
    device="cuda",
    execution=ExecutionConfig(
        mode="fsdp",
        world_size=8,
        fsdp_config=FSDPConfig(
            shard_strategy="full",
            mixed_precision="bf16",
        ),
    ),
)
exp.run()
```

### DeepSpeed ZeRO

```python
from wetrain import TorchExperiment, ExecutionConfig, DeepSpeedZeROConfig

exp = TorchExperiment("deepspeed-demo")
exp.torch(
    model=model,
    optimizer=optimizer,
    dataloader=dataloader,
    loss_fn=loss_fn,
    device="cuda",
    execution=ExecutionConfig(
        mode="deepspeed_zero",
        world_size=4,
        deepspeed_zero_config=DeepSpeedZeROConfig(
            stage=2,
            offload_optimizer=False,
        ),
    ),
)
exp.run()
```

**Requirements**: `pip install deepspeed`

### Gradient Checkpointing

Save memory at the cost of extra computation:

```python
from wetrain import ExecutionConfig, GradientCheckpointingConfig

exp.torch(
    model=model,
    optimizer=optimizer,
    dataloader=dataloader,
    loss_fn=loss_fn,
    device="cuda",
    execution=ExecutionConfig(
        gradient_checkpointing=GradientCheckpointingConfig(
            enabled=True,
            checkpoint_layers={"transformer_layer"},
        ),
    ),
)
```

### Multi-Node Training

For multi-node DDP or FSDP, set the `init_method`:

```python
from wetrain import ExecutionConfig

exp.torch(
    ...,
    execution=ExecutionConfig(
        mode="ddp",
        world_size=16,  # 2 nodes × 8 GPUs
        rank=int(os.environ["RANK"]),
        init_method="env://",
    ),
)
```

Launch:

```bash
torchrun \
    --nnodes=2 \
    --nproc_per_node=8 \
    --rdzv_id=100 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=node1:29400 \
    train.py
```

---

## Next Steps

- Read the [API Reference](API_REFERENCE.md) for detailed class documentation.
- Explore built-in agents in `src/wetrain/agents/`.
- Check out `tests/benchmark/` for performance baselines.
- Join the community: [GitHub Discussions](https://github.com/isLinXu/WeTrain/discussions)
