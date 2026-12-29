# Changelog

## 0.1.4

- Add opt-in `wetrain.protect` for a PyTorch optimizer, HF Trainer, TRL SFTTrainer or Lightning Trainer. Veto non-finite and oversized gradients before the native write.
- Scale per-group learning rates during recovery under an intervention policy. Optionally undo a non-finite update by restoring both parameters and optimizer state.
- Compare clean, fault-injected and guarded runs on CPU. Keep `attach` read-only and expose both paths in the bilingual guides and website.

## 0.1.3

- Observe a PyTorch optimizer, Hugging Face Trainer, TRL SFTTrainer or Lightning Trainer with `wetrain.attach`. Inspect native progress, log timing and non-finite values without enabling interventions.
- Record optional JSONL traces for offline replay. Detect conflicting paths and report I/O failures separately from training failures.
- Add PyTorch and TRL extras, four offline CPU training examples, native parity tests and a bilingual framework selector.

## 0.1.2

- Replay gradient-norm and KL limits on CSV logs with `wetrain-control replay`. Compare decisions in an HTML report or export a JSON summary. The CLI reports missing files, empty logs and absent metrics.
- Preserve non-finite PyTorch and NumPy scalars in the pre-update gate, distributed checks, flight recorder and RL metric adapters.
- Support native Hugging Face Trainer callback events and optimizer binding without a matching optimizer node in the WeTrain graph.
- Show runnable examples when opening the CLI, explain how to install server dependencies and parse Windows drive paths in workload factories.

## 0.1.1

The runtime repository now links to the v0.1.0 paper snapshot. Experiment queues and the PyTRIO example run directly from the current checkout.

- On Python 3.10, a shadow branch that exceeds its asynchronous deadline now reports a timeout separately from other execution errors.
- Static checking of the TRL callback no longer requires optional Transformers types. At runtime the callback still inherits TrainerCallback when importable and falls back to object otherwise.
- Test infrastructure only. JAX and Keras jobs install SciPy, the TensorFlow CPU 2.20 job pins NumPy 2.2.6, and runtime fixtures explicitly authorize their mutations. Base dependencies and default intervention permissions are unchanged.

## 0.1.0

First public release of WeTrain. See the [release notes](https://github.com/isLinXu/WeTrain/releases/tag/v0.1.0) for installation, supported workloads and evaluation limits.

- Bridge adapters for framework-owned loops and managed PyTorch execution.
- Pre-update gates, distributed decisions, rollback and experiment replay.
- Six offline CPU demos and scripts to reproduce the technical report.
