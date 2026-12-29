# Hugging Face Trainer DDP joint checkpoint recovery evidence (2026-11-14)

`tests/integration/test_hf_trainer_distributed_control.py::test_real_hf_trainer_gloo_resume_matches_uninterrupted_run`
verifies native Hugging Face checkpoint recovery together with WeTrain sidecar
restore across two CPU Gloo ranks. Every phase asserts that Trainer is actually
wrapped in `DistributedDataParallel`.

The test runs a deterministic four-step classifier with SGD momentum and a
governed LR Agent in three phases:

1. An uninterrupted four-step reference.
2. A fresh run stopped after step 2, after HF writes `checkpoint-2` and the
   callback publishes the matching WeTrain sidecar.
3. A new two-rank process group resumed through HF's
   `resume_from_checkpoint=".../checkpoint-2"`; each callback restores sidecar
   step 2 before observing step 3.

The Agent changes LR after observing step 3, so the fourth native update
consumes the controlled value. For each rank, the split and resumed runs
reconstruct the uninterrupted LR trajectory `[0.08, 0.08, 0.08, 0.025]` and
the exact sequence of sample indices observed in model forward passes. The
rank-local loss trajectories, final parameters, SGD momentum state, Agent
checkpoint state, and intervention counters also match the uninterrupted run.
Both ranks finish with identical model, optimizer, Agent, and governance state.
The WeTrain sidecars at steps 2 and 4 are present; the step-2 payload contains
the Agent state before its LR intervention (`observed_steps=[1, 2]`).

Verified with Python 3.12.14, PyTorch 2.6.0+cu124, Transformers 5.19.0, and
Accelerate 1.15.0. The focused test passed (`1 passed in 23.36s`). The host
kernel is 5.4.250 and PyTorch emitted its advisory about possible hangs on
kernels below 5.5; the bounded CPU test completed. Scope is one machine, two
Gloo ranks, a randomly initialized model, deterministic map-style synthetic
data, and `dataloader_num_workers=0`. It does not cover GPU/NCCL, multiple
nodes, worker-local RNG/cursors, sharded engines, or other framework recovery.

Reproduce with:

```bash
PYTHONPATH=src python -m pytest -q \
  tests/integration/test_hf_trainer_distributed_control.py -k resume
```
