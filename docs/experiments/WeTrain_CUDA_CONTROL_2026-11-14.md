# Single-device CUDA control evidence (2026-11-14)

The parameterized real-framework regressions now run their same native-control
contracts on CPU and CUDA:

- `tests/integration/test_foreign_framework_e2e.py::test_real_hf_trainer_lr_intervention_matches_native_reference[cuda]`
  runs the actual Hugging Face `Trainer` on CUDA. The baseline matches the
  observe-only callback, while the Agent-controlled optimizer consumes
  `[0.08, 0.025, 0.025]` and matches a native callback that applies the same LR
  after step 1.
- `tests/integration/test_foreign_framework_e2e.py::test_real_ultralytics_yolo_lr_and_stop_match_native_references[cuda]`
  runs a random-init Ultralytics YOLO model on CUDA with local synthetic
  detection data. The observe-only model state matches the native baseline;
  the Agent LR is consumed by the next native update and the resulting model
  state matches the hand-controlled native reference.
- `tests/integration/test_foreign_framework_e2e.py::test_real_hf_trainer_gradient_clip_binding_matches_native_reference[cuda]`
  runs HF's actual CUDA optimizer path with `GradientClipAgent` writing the
  governed `TrainingArguments.max_grad_norm` binding from `1.0` to `0.03`.
  The consumed threshold sequence is `[1.0, 0.03, 0.03]`, and the Agent run
  matches a Trainer whose native callback applies the same threshold.
- `tests/integration/test_lightning_control_e2e.py::test_lightning_native_observation_and_agent_lr_match_native_references`
  runs a real PyTorch Lightning Trainer on CPU and CUDA for three
  initial-model seeds. The shared backend-contract helper checks observe-only
  equivalence and compares Agent control with the manual native reference for
  model/optimizer state, loss trajectory and consumed LR values.
- `tests/integration/test_lightning_control_e2e.py::test_lightning_native_checkpoint_resumes_matching_wetrain_sidecar[gpu]`
  saves a native Lightning checkpoint and matching WeTrain sidecar at step 2,
  resumes on CUDA to step 4, and matches the uninterrupted run's model,
  momentum, LR sequence, Agent state and governance count.

The CPU and CUDA cases each passed for the HF Trainer LR control, HF gradient
clipping, Lightning LR control and joint resume, and YOLO LR control. Verification used
Python 3.12.14, PyTorch 2.6.0+cu124, Transformers 5.19.0, PyTorch Lightning
2.6.6, Ultralytics 8.4.213, and one NVIDIA GeForce RTX 4090 D. Each test uses a
small randomly initialized model, deterministic synthetic data, and a single
training process. This is evidence for actual single-device CUDA
callback/write-back behavior; it does not cover multi-GPU/NCCL, multi-node,
pretrained-model quality, or distributed checkpoint recovery. Ultralytics
8.4.213 does not enable its DDP path for CPU devices, and the validation host
has only one CUDA device.

Reproduce with:

```bash
PYTHONPATH=src python -m pytest -q tests/integration/test_foreign_framework_e2e.py \
  -k 'real_hf_trainer_lr_intervention_matches_native_reference or real_ultralytics_yolo_lr_intervention_matches_native_reference'
PYTHONPATH=src python -m pytest -q tests/integration/test_lightning_control_e2e.py
```
