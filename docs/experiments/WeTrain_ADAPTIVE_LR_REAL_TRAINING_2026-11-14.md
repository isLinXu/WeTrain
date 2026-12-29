# Adaptive LR real-training effectiveness probe (2026-11-14)

`tests/integration/test_adaptive_lr_real_training.py` checks a real PyTorch
optimizer loop through `Experiment.foreign_adapter()`. The task is a full-batch
linear regression with `nn.Linear(1, 1)` on three fixed points
`x = [-1, 0, 1]`, `y = 2x + 1`, using MSE and SGD for 12 updates. The initial LR
is intentionally unstable at `1.5`; model initialization varies by seed, while
each seed's baseline, observe-only, manual-reference and Agent runs share the
exact same initial parameters, data and step budget.

For each of five seeds (`13`, `29`, `47`, `71`, `101`), the test uses the shared
`assert_backend_update_contract()` gate to verify native baseline/observe-only
equivalence and compare the Agent run with a manually controlled native run.
It checks model state, optimizer state, the complete training-loss trajectory,
update count and LR consumed by every update. The Agent schedule is
`[1.5, 1.5, 1.5, 0.75, 0.375, ...]`; the native reference applies that same
schedule directly to SGD. Every arm completes all 12 updates, and the Agent
executes two governed LR changes.

The post-training MSE (evaluated after the twelfth optimizer update, without an
extra update) was:

| Seed | Fixed-LR baseline | Adaptive-LR Agent |
| ---: | ---: | ---: |
| 13 | 18,189,498 | 4.03e-9 |
| 29 | 279,126.375 | 6.22e-11 |
| 47 | 60,576,052 | 1.34e-8 |
| 71 | 29,702,938 | 6.61e-9 |
| 101 | 20,279,212 | 4.51e-9 |

This is evidence that the control loop can react to an overly aggressive LR and
improve a real native training objective under an equal update budget. The
workload is a small, deliberately LR-sensitive regression; these results do
not establish general gains, realistic model quality, cross-task transfer, or
benefits for well-tuned fixed-LR baselines.

Verified with Python 3.12.14 and PyTorch 2.6.0+cu124 on CPU:

```bash
PYTHONPATH=src python -m pytest -q tests/integration/test_adaptive_lr_real_training.py
```
