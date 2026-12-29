# PyTorch Lightning native control evidence (2026-11-14)

`tests/integration/test_lightning_control_e2e.py` runs a real Lightning
`Trainer` (not a simulated callback) with a deterministic classifier and fixed
data on CPU and one CUDA device. The callback observes each completed training
batch after its optimizer update(s), which gives LR write-back an explicit
next-batch boundary. Its checkpoint hooks publish a WeTrain sidecar marker
into Lightning's native checkpoint and restore the exact sidecar when Lightning
loads that checkpoint.

The test compares four runs:

1. Native Lightning baseline.
2. WeTrain observe-only; final parameters match the baseline.
3. WeTrain with a governed Agent changing LR from `0.08` to `0.025` after the
   first batch.
4. Lightning reference with the same LR changed manually at that batch boundary.

The comparison runs on CPU and CUDA for three initial-model seeds (`913`,
`2718`, `4049`). Each seed/device pair compares native baseline, observe-only,
Agent-controlled and manual native-control runs. Both controlled runs consume
`[0.08, 0.025, 0.025]`; Agent and manual native-control final parameters match
each other and differ from the no-agent baseline. Observe-only parameters match
the baseline, and the Agent consumes exactly one governance call. Parameters
are copied back to CPU before comparison so the same assertions apply on both
devices.

The four-run comparison uses the shared
`wetrain.testing.assert_backend_update_contract()` helper. It compares model
state, optimizer state (including SGD momentum), loss trajectory, update count
and the LR values consumed by each native update.

A second lifecycle test on both CPU and CUDA compares an uninterrupted
four-step run with a split run that saves at step 2 and resumes through
Lightning's `ckpt_path` at step 4. The native checkpoint restores model and
SGD momentum; the callback restores WeTrain Agent and governance state from the
exact step-2 sidecar. Final model parameters, optimizer state, LR trajectory,
Agent state, and intervention count match the uninterrupted run. The test uses
a deterministic two-batch epoch so the boundary is reproducible; it does not
establish arbitrary sampler, worker, or iterable-dataset cursor recovery.

`test_lightning_manual_multiple_optimizers_share_governed_lr_control` exercises
two manual optimizers on CPU. Lightning advances `global_step` twice per batch
in this case, while WeTrain reports once at the batch boundary and scales all
optimizer parameter groups together. The Agent-controlled run matches a native
reference with the same LR scale, including model parameters and both optimizer
states. A callback-boundary scheduler test also confirms that configured LR
schedulers disable governed LR writes unless a schedule-aware binding or
write-back hook is supplied. The callback rejects a step increase larger than
the configured optimizer count, which indicates missed batch callbacks or
multiple updates per optimizer within a batch.

Verified with Python 3.12.14, PyTorch 2.6.0+cu124, and PyTorch Lightning 2.6.6.
The native-update and checkpoint-resume comparisons use both
`Trainer(accelerator="cpu", devices=1)` and
`Trainer(accelerator="gpu", devices=1)` on an NVIDIA GeForce RTX 4090 D.
Lightning's documented
callback hooks allow custom values in the full native checkpoint and restore
them on load; its
`Trainer.fit(ckpt_path=...)` resumes native training state ([callback hooks](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.Callback.html),
[checkpoint resume](https://lightning.ai/docs/pytorch/stable/reference/common/checkpointing_basic)).
These tests are optional and are included in `scripts/verify_foreign_trainers.py`
when `pytorch-lightning` is installed. The default test environment has no
Lightning installation. This evidence does not certify distributed Lightning,
other GPU models, every Lightning release, arbitrary data-loader recovery, or
model-quality improvement.

```bash
pip install -e ".[lightning]"
PYTHONPATH=src python -m pytest tests/integration/test_lightning_control_e2e.py -q
```
