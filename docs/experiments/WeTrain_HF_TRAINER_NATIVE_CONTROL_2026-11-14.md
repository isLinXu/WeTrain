# Hugging Face Trainer native control evidence (2026-11-14)

`tests/integration/test_foreign_framework_e2e.py::test_real_hf_trainer_lr_intervention_matches_native_reference[cpu]`
uses a real CPU `transformers.Trainer`, a deterministic tiny classifier, fixed
data, SGD, and WeTrain's `HFTrainerWeTrainCallback`.

It checks two native-update contracts:

1. An observe-only callback produces the same parameter trajectory as a Trainer
   with no WeTrain callback.
2. An Agent changes LR from `0.08` to `0.025` after the first step. The actual
   per-forward LR sequence is `[0.08, 0.025, 0.025]`, and final parameters match
   a separate Trainer whose native callback applies that same step-boundary LR
   schedule manually.

The test exposed that Trainer log metadata can lag the live optimizer LR. Using
the stale `learning_rate` log value as the next observation caused the foreign
adapter to write the initial value back after one controlled update. The HF
callback now prefers the live bound optimizer or `LearningRateBinding` value;
log metadata remains the fallback when no native LR source is bound.

The same file also contains
`test_real_hf_trainer_gradient_clip_binding_matches_native_reference[cpu]`. It binds
`NativeControlBinding` to the live `TrainingArguments.max_grad_norm`, and the
built-in `GradientClipAgent` reduces that native threshold from `1.0` to
`0.03`. HF reports the signal under `grad_norm`; the callback now also publishes
it as WeTrain's shared `gradient_norm` metric so signal-aware Agents see it.
The threshold consumed before each forward/update is `[1.0, 0.03, 0.03]`; the
Agent-controlled Trainer matches the manual native callback parameter by
parameter, while the observe-only run matches the unmodified Trainer.
Its CUDA parameter is covered by the [single-device CUDA control evidence](WeTrain_CUDA_CONTROL_2026-11-14.md).

## Native checkpoint and WeTrain sidecar resume

`test_real_hf_native_checkpoint_resumes_wetrain_sidecar` runs a deterministic
four-step CPU Trainer with SGD momentum. It saves at step 2, stops, constructs a
new Trainer, and resumes through HF's `resume_from_checkpoint`. The WeTrain
callback publishes its sidecar from `on_save` and restores the exact matching
sidecar after HF restores its native checkpoint. The resumed run matches the
uninterrupted run's final model parameters, momentum buffers, consumed LR
trajectory, Agent checkpoint state, and intervention count. The Agent's step-3
LR decision is reflected in the native update at step 4.

Checkpoint/log steps must align: each native save needs a WeTrain observation
at the same `global_step`. Missing, mismatched, or unpublished required
sidecars fail closed. The sidecar contains control-plane state only; model,
optimizer, sampler and RNG recovery remain HF's responsibility.
A separate two-process CPU Gloo test verifies the adapter's collective sidecar
restore and the HF writer-only `on_save` path. It does not run a distributed HF
Trainer or certify distributed model/optimizer recovery.

## Causal language model workload

`test_real_hf_trainer_causal_lm_lr_intervention_matches_native_reference` runs a
small causal Transformer through the real Hugging Face `Trainer`. The model uses
a future-token attention mask and shifted next-token cross entropy. An
observe-only callback matches the unmodified Trainer; the Agent-controlled run
consumes `[0.08, 0.025, 0.025]` and matches a Trainer whose native callback sets
the same LR after step 1. Final parameters match and the Agent consumes one
governed intervention. This cross-check covers the Trainer/model-task
combination with random synthetic tokens; it does not measure language quality
or exercise a pretrained large language model.

This additional case was run on Python 3.12.14, PyTorch 2.6.0+cu124, and
Transformers 5.19.0 with `TrainingArguments(use_cpu=True)`. It is separate from
the earlier HF resume evidence above, which used Transformers 4.57.1.

Verified in Python 3.12.14 with PyTorch 2.6.0, Transformers 4.57.1, and
Accelerate 1.15.0, with `TrainingArguments(use_cpu=True)`. Python 3.10/3.11 CI
environments used for this repository do not install Transformers, so this
optional test skips there. This note documents the CPU cases; the single-device
CUDA case is documented in the [CUDA control evidence](WeTrain_CUDA_CONTROL_2026-11-14.md),
and the real two-rank Trainer path is documented in the DDP evidence notes.
These small synthetic runs do not certify TRL, LLaMA-Factory, Lightning,
pretrained-model quality improvement, or other version combinations.

```bash
PYTHONPATH=src python -m pytest \
  tests/integration/test_foreign_framework_e2e.py -q
```
