# Managed `ReduceLROnPlateau` control evidence (2026-11-15)

`TorchRuntimeAdapter.step()` previously called every scheduler as `step()` after
the optimizer update. `ReduceLROnPlateau` requires a metric argument, so the
managed runtime marked the step failed after the weights had already changed and
did not advance the scheduler. A simple managed repro with a one-step goal
returned `state.status == "failed"`, `scheduler.last_epoch == 0`, and a non-empty
SGD optimizer state.

Managed Torch now advances `ReduceLROnPlateau` with the current training loss
after the optimizer update. Distributed runs average that scalar across ranks
even when `ExecutionConfig.sync_metrics=False`; otherwise each rank could make a
different scheduling decision from its local batch. Non-finite loss values do
not advance the plateau scheduler. Other scheduler classes retain their
no-argument `step()` behavior.

`ReduceLROnPlateau` is now part of the supported Torch execution-spec scheduler
subset. Export preserves its constructor settings and state. Non-finite initial
state values such as `best=inf` use an explicit JSON-safe sentinel and are
restored to Python floats, so a fresh plateau spec passes strict JSON encoding.

Verification in the Python 3.12.14 / PyTorch 2.6.0+cu124 environment:

- Managed SGD + plateau scheduling matches a manually controlled native run at
  each update, including consumed learning rates `[0.1, 0.1, 0.05]`, final LR
  `0.025`, scheduler history, and model parameters.
- Two-rank CPU/Gloo DDP with different rank-local targets produces identical
  scheduler state and LR on both ranks with `sync_metrics=True` and `False`.
- An unstepped `mode="max"` scheduler exports to strict JSON and rebuilds with
  its mode, factor, patience, threshold, floor, and initial `best=-inf` intact.
- Related managed runtime, execution-spec, scheduler refactor, sampler, and
  distributed launcher tests: **92 passed, 3 subtests passed**.
- The same managed, spec, and two-rank Gloo regressions pass on Python 3.11.16 /
  PyTorch 2.5.1+cu121: **4 passed**.
- Full suite on Python 3.12.14 / PyTorch 2.6.0+cu124: **2091 passed, 56
  skipped, 3 subtests passed**.

The managed runtime has no validation loop, so this scheduler monitors training
loss. Validation-driven scheduling remains the responsibility of an external
framework loop connected through the Bridge. These checks cover local CPU/Gloo;
they do not establish DeepSpeed engine scheduling or GPU/NCCL behavior.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src python -m pytest -q \
  tests/integration/test_torch_runtime_contracts.py \
  tests/integration/test_torch_specs_mvp.py \
  tests/unit/test_step_refactor.py \
  tests/unit/test_sampler_epoch_order.py \
  tests/integration/test_distributed_launchers_mvp.py
```
