# CUDA Graph tensor learning-rate control evidence (2026-11-15)

PyTorch permits tensor-valued learning rates for supported optimizer modes,
including `capturable=True` ([Adam API](https://docs.pytorch.org/docs/stable/generated/torch.optim.adam.Adam_class.html)). Rebinding an optimizer group's LR tensor to a Python float can leave an already captured graph referencing the old tensor. The foreign and managed LR write path now updates supported scalar tensors in place, preserving their object identity, device, and dtype while keeping the same proportional group scaling and rollback behavior.

`tests/integration/test_foreign_framework_e2e.py::test_foreign_lr_writeback_preserves_captured_cuda_graph_tensor` captures a real CUDA Graph around a `torch.optim.Adam(capturable=True)` update. It compares an Agent-controlled run with a native reference that mutates the same LR tensor in place. The two replays consume `[0.1, 0.05]`; losses and final parameters match, the optimizer's parameter group still references the captured tensor, and the Agent uses one governed intervention. A unit test separately checks tensor identity and cross-group ratio preservation.

Verified with Python 3.12.14, PyTorch 2.6.0+cu124, and an NVIDIA GeForce RTX 4090 D. This covers one local CUDA device and a small deterministic model; it does not establish distributed CUDA Graph behavior, `torch.compile`, other optimizers or accelerators, or model-quality improvement.

```bash
PYTHONPATH=src python -m pytest \
  tests/unit/test_foreign_audit_regressions.py::test_learning_rate_tensor_writeback_preserves_tensor_identity_and_group_ratios \
  tests/integration/test_foreign_framework_e2e.py::test_foreign_lr_writeback_preserves_captured_cuda_graph_tensor -q
```
