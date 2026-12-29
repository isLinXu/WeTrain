# PyTorch Lightning validation control evidence (2026-11-15)

The WeTrain Lightning callback now reads aggregated `val_*` values from
`trainer.callback_metrics` in Lightning's `on_validation_end` hook. That hook is
documented as running when the validation loop ends
([Lightning callback API](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.Callback.html));
the callback skips Lightning's pre-training sanity validation and requires the
configured goal metric to match its logged name, such as `val_loss`.

`tests/integration/test_lightning_control_e2e.py::test_lightning_validation_metric_drives_agent_lr_before_next_update`
runs real CPU Lightning Trainers through four deterministic paths: baseline,
observe-only, WeTrain Agent control, and a manual native-control reference. The
validation metric at native step 2 causes the Agent to set LR from `0.08` to
`0.025`; the next two optimizer updates consume `[0.025, 0.025]`. Agent and
manual-reference model parameters match, observe-only matches baseline, and the
Agent uses one governed intervention.

`test_lightning_validation_goal_stops_at_matching_native_update` compares a
validation-goal stop with a native callback stop. Both stop after exactly two
updates and produce matching model parameters and LR trajectories. The default
Lightning sanity validation runs before training in these tests and does not
trigger a control decision.

The complete Lightning control module passed with 14 tests on Python 3.12.14,
PyTorch 2.6.0+cu124, and PyTorch Lightning 2.6.6. Existing update and checkpoint
resume cases include CPU and single-device CUDA runs on an NVIDIA GeForce RTX
4090 D; the new validation-driven cases use CPU. This does not verify
distributed Lightning, other framework versions, custom validation metric
names without a `val_` prefix, or model-quality improvement.

```bash
pip install -e ".[lightning]"
PYTHONPATH=src python -m pytest tests/integration/test_lightning_control_e2e.py -q
```
