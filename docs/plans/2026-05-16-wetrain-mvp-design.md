# WeTrain MVP Design

## Goal

Deliver a from-zero-to-one MVP that turns the product docs into a runnable local framework.

This MVP does not try to implement the full "training operating system" vision. It focuses on the smallest closed loop that proves the product direction:

1. A human defines a training goal.
2. A runtime executes a training graph.
3. State is collected as structured data on every step.
4. An agent observes that state and can mutate the graph.
5. A timeline records what happened and why.

## Scope

The first slice is intentionally local and lightweight:

- Single-process runtime
- Python-first SDK
- Mutable graph represented as typed nodes
- Structured training state
- Agent action protocol
- Event timeline
- One runnable example

Out of scope for this MVP:

- Distributed backends
- Real PyTorch/FSDP/DeepSpeed integration
- UI
- Persistent vector memory / knowledge graph
- Multi-agent orchestration

## Architecture

### `Goal`

Represents the optimization intent and constraints.

Example:

```python
Goal(
    primary_metric="loss",
    direction="min",
    target=0.02,
    max_steps=80,
)
```

### `Graph`

Represents the mutable runtime graph as named nodes. Nodes are lightweight descriptors in this MVP, but the graph still supports mutation so agents can change runtime behavior without rewriting the training loop.

Core node kinds:

- `dataset`
- `model`
- `optimizer`
- `metric`
- `agent`

### `State`

Captures the structured state of training at each step. For MVP we expose:

- `step`
- `epoch`
- `loss`
- `learning_rate`
- `best_metric`
- `goal_progress`
- `status`
- free-form diagnostics

### `Runtime`

Executes a user-provided step function and manages the loop:

1. run train step
2. update state
3. emit event
4. let agents observe and act
5. stop when goal reached or max steps exceeded

### `Agent`

Uses a simple protocol:

```python
agent.observe(state)
decision = agent.decide(graph, state)
agent.apply(graph, runtime, decision)
```

The built-in MVP agent is `AdaptiveLRAgent`. It reduces learning rate when loss plateaus.

## Package Layout

```text
src/wetrain/
  __init__.py
  agent.py
  events.py
  experiment.py
  goal.py
  graph.py
  runtime.py
  state.py
```

## Verification Plan

- unit test graph mutation
- unit test adaptive agent learning-rate reduction
- unit test end-to-end experiment run
- runnable example from `examples/linear_regression_mvp.py`

## Why This Slice

This MVP proves the most important product claim from the docs:

"training is no longer just a loop; it becomes an observable, mutable, agent-supervised runtime."

If this slice is clean, we can later swap the runtime backend to real PyTorch and extend the graph/state/agent protocol without breaking the public SDK shape.
