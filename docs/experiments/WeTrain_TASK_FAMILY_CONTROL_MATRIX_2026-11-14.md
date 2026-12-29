# Task-family control matrix evidence (2026-11-14; expanded 2026-11-15)

`tests/integration/test_task_family_control_matrix.py` exercises one common
`Experiment.foreign_adapter` control path with nine small, real CPU PyTorch
training objectives:

| Family | Native model/objective exercised |
| --- | --- |
| Regression | MLP with mean-squared error |
| Image classification | Convolutional classifier with cross entropy |
| Detection | Objectness BCE plus box regression loss |
| Sequence/language | Embedding projection with next-token cross entropy |
| Generation | Causal Transformer decoder with autoregressive next-token loss |
| Diffusion | Timestep-conditioned denoiser trained to predict sampled noise |
| Multimodal | Fused image and text encoders with classification loss |
| RL | Categorical policy with a policy-gradient surrogate |
| GAN | Generator and discriminator trained with separate optimizers |

The causal language model uses an explicit future-token attention mask. Its
control-matrix case compares native and governed optimizer updates; a separate
check verifies greedy decoding and confirms that changing future input tokens
does not change earlier-position logits.

For each of the eight single-optimizer families, fixed initial parameters and
batches are used to compare:

1. A native optimizer trajectory with constant LR against a foreign adapter
   that only observes and reports the same steps.
2. A native trajectory that changes LR at the step boundary against a governed
   WeTrain Agent that requests that same LR after step one. The parameter values
   and the LR consumed by each following native update are compared.
3. A native trajectory that enables max-gradient-norm clipping before step two
   against a governed `NativeControlBinding` write after step one. The test
   checks the bound value consumed at every update and compares final parameters
   with the manual native-clipping reference; the unclipped run must differ.

The original 15-test matrix passed on both supported local runtime combinations.
On 2026-11-15, it was expanded to 17 tests by adding the diffusion denoising
objective to the LR and gradient-clipping control comparisons. The expanded
matrix now also contains a four-run GAN comparison (native baseline, observe-
only, governed two-optimizer LR control, and manual native-control reference).
It verifies unchanged generator/discriminator parameters and optimizer states
under observation, then exact agreement with the native reference after the
Agent scales both optimizer LRs while preserving their ratio. The current
18-test matrix passes on both combinations: Python 3.12.14 / PyTorch 2.6.0+cu124
and Python 3.11.16 / PyTorch 2.5.1+cu121 (`18 passed` on each).
The tests execute CPU tensors and tiny synthetic models. They verify actual
PyTorch forward/backward/optimizer behavior and shared LR/scalar-control
semantics, but do not certify accuracy, training benefit, CUDA, distributed
execution, large language models, or the APIs of Hugging Face, Lightning, YOLO,
DeepSpeed, or other native trainers. Those remain separate acceptance items.

Run it with:

```bash
PYTHONPATH=src python -m pytest tests/integration/test_task_family_control_matrix.py -q
```

The foreign endpoint verifier also runs this matrix whenever PyTorch is
installed, so it is part of the repeatable integration gate.
