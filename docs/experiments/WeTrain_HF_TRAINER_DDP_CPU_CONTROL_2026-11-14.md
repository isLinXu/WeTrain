# Hugging Face Trainer DDP CPU control evidence (2026-11-14)

`tests/integration/test_hf_trainer_distributed_control.py::test_real_hf_trainer_gloo_lr_control_matches_native_reference`
runs a real Hugging Face `Trainer` with Accelerate and two CPU Gloo ranks. The
test asserts `Trainer.model_wrapped` is `torch.nn.parallel.DistributedDataParallel`
on both ranks in every scenario, so a process group without actual Trainer DDP
does not count as passing evidence.

The deterministic tiny classifier is trained through four fresh runs:

1. Native Trainer baseline, with no WeTrain callback.
2. Observe-only WeTrain callback.
3. A native callback that changes optimizer LR after global step 1.
4. A governed WeTrain LR Agent that makes the same change through the HF callback.

At both ranks, the LR consumed by the three optimizer updates is
`[0.08, 0.025, 0.025]` for the controlled runs. The baseline and observe-only
runs match by rank; the native-reference and Agent-controlled model states,
optimizer states, and rank-local loss trajectories match. The test also checks
that both ranks finish with the same Agent checkpoint state and one recorded
LR intervention. This exercises HF callback collectives together with real DDP
gradient synchronization and native optimizer updates.

Verified with Python 3.12.14, PyTorch 2.6.0+cu124, Transformers 5.19.0, and
Accelerate 1.15.0. The focused test passed (`1 passed in 28.37s`). The host
kernel is 5.4.250; PyTorch emitted its advisory that kernels below 5.5 may hang,
but the bounded two-process test completed. The run uses `TrainingArguments`
with `use_cpu=True`, local synthetic data, and a randomly initialized model; it
does not establish GPU/NCCL, multi-node, sharded-engine, checkpoint/data-state
recovery, or model-quality coverage. Distributed callback invocations must
reach `on_log` on every rank in the same order.

Reproduce with:

```bash
PYTHONPATH=src python -m pytest -q \
  tests/integration/test_hf_trainer_distributed_control.py
```
