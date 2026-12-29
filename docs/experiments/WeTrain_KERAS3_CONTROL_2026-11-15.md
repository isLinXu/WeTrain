# Keras 3 callback control evidence — 2026-11-15

This note records Keras 3 foreign-loop integration checks. Keras owns the
`Model.fit()` loop, optimizer update and native checkpoint. WeTrain only observes
batch logs, writes back a governed scalar LR, and propagates a cooperative stop.

The real CPU runs used Python 3.12.14 and Keras 3.15.1 with three backends:
PyTorch 2.6.0+cu124 (`KERAS_BACKEND=torch`, CUDA hidden), JAX 0.11.2
(`KERAS_BACKEND=jax`, `JAX_PLATFORMS=cpu`), and TensorFlow 2.20.0
(`KERAS_BACKEND=tensorflow`, `tensorflow-cpu`), with NumPy 2.5.4. No model
weights or large artifacts were added to the repository.

All 23 CPU-backend checks passed on each backend:

- A no-intervention `Model.fit()` run and a WeTrain observation-only run each
  performed six optimizer updates and ended with exactly equal model weights.
- A governed LR change from 0.1 to 0.05 after update 1 matched a hand-controlled
  Keras callback's consumed LR sequence and final model weights; the intervention
  budget recorded one LR change.
- A goal-triggered stop matched a native Keras callback at optimizer update 1,
  including final model weights and update count.
- A real `.keras` `ModelCheckpoint` saved step 1 before the WeTrain LR callback.
  The callback then published the matching sidecar; a fresh model restored both,
  replayed LR 0.05 over the native checkpoint's 0.1, and matched one more update
  from a hand-controlled native reference exactly.
- Dependency-free contract tests covered scalar LR read/write/readback, invalid
  and scheduled LR rejection, schedule observation-only mode, exact callback
  cadence, skipped-update rejection, known multi-replica rejection, and exact
  WeTrain sidecar-step restore with native LR replay. A separate contract test
  confirms functional backend state is synchronized before callback control.
- An additional conditional CUDA test compares governed Keras/PyTorch training
  against a manual native LR reference. It requires a visible CUDA device and
  skips on CPU-only or non-PyTorch backends.
- A validation-driven `val_loss` goal was observed after each epoch without
  incrementing the optimizer step. The Agent held off batch decisions, applied
  LR 0.05 after the first validation, and matched a manual epoch-end LR callback
  in the next epoch's consumed LR sequence and final weights on all three CPU
  backends. A separate native-reference check confirms a `val_loss` goal stops
  exactly after the validation boundary's last optimizer update. A requested
  `val_*` goal that never appears is recorded in callback diagnostics.
- Five synthetic task-family models each compared the Agent-controlled LR
  trajectory and final weights with an independently constructed native Keras
  reference: image classification, causal next-token prediction with a causal
  attention mask, two-branch vision/language fusion, box regression plus class
  logits, and policy/value heads. All five comparisons passed on each CPU
  backend. These are control-contract tests, not model-quality evaluations.

For the TensorFlow environment, install:

```bash
python -m pip install -e ".[dev,keras]" numpy tensorflow-cpu==2.20.0
```

Commands used for the focused real runs:

```bash
CUDA_VISIBLE_DEVICES='' KERAS_BACKEND=torch \
PYTHONPATH=src python -m pytest \
  tests/unit/test_keras_adapter.py tests/integration/test_keras_control_e2e.py \
  -q --tb=short

JAX_PLATFORMS=cpu KERAS_BACKEND=jax \
PYTHONPATH=src python -m pytest \
  tests/unit/test_keras_adapter.py tests/integration/test_keras_control_e2e.py \
  -q --tb=short

CUDA_VISIBLE_DEVICES='' KERAS_BACKEND=tensorflow \
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
PYTHONPATH=src python -m pytest \
  tests/unit/test_keras_adapter.py tests/integration/test_keras_control_e2e.py \
  -q --tb=short

KERAS_BACKEND=torch CUBLAS_WORKSPACE_CONFIG=:4096:8 \
PYTHONPATH=src python -m pytest \
  tests/integration/test_keras_control_e2e.py::test_keras_torch_cuda_lr_matches_manual_controlled_reference \
  -q --tb=short
```

Result: `23 passed` on each CPU backend; the conditional CUDA test skips there.
The single-GPU CUDA test separately passed on the RTX 4090. Keras emitted
NumPy `__array__` deprecation warnings; all behavioral comparisons passed. The
simulated demo and real `examples/keras_wetrain_demo.py --real` smoke test passed on all three
backends; each real demo observed four updates and finished at LR 0.05.

The conditional CUDA test also passed on a single NVIDIA GeForce RTX 4090 D
with PyTorch 2.6.0+cu124 and Keras 3.15.1. The model stayed on `cuda:0`; the
Agent-controlled LR trajectory and final weights matched the manual native
Keras reference. The Keras/PyTorch/JAX/TensorFlow CI jobs use CPU, so this is
local single-GPU evidence and not a GPU CI or multi-GPU result.
With CUDA visible, the complete Keras/PyTorch targeted suite finished with
`24 passed`; CPU-only and non-PyTorch runs execute 23 checks and skip the
conditional GPU test. The full test invocation on the three CPU backends also
passed: `23 passed, 1 skipped` on each backend.

Coverage is limited to these Keras/PyTorch, Keras/JAX, and Keras/TensorFlow
versions, tiny SGD models and single-device paths: CPU for all three backends,
plus PyTorch on one GPU. Native-save/sidecar pairing remains caller-managed.
No multi-worker, multi-replica, distributed, JAX/TensorFlow GPU, or model-quality
claim is made. `steps_per_execution` must be 1;
scheduled LR is observation-only, and known multi-replica strategies are
rejected. On JAX, the callback uses Keras' state-sync hook at each control
boundary so the external functional optimizer state is current before LR
read/write.
