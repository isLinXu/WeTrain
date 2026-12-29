# Managed Torch Gradient Clipping — 2026-11-14

## Finding

`set_max_grad_norm` previously updated the graph and control state without changing
the Managed Torch optimizer step. An intervention could therefore be recorded as
successful while leaving the gradients passed to `optimizer.step()` untouched.

## Change

Managed Torch now applies a governed global L2 gradient threshold after backward
and before the optimizer update. The step reports both `gradient_norm` before
clipping and `gradient_norm_after_clip`. `GradientClipAgent` can request a
threshold after the observed pre-clip norm crosses its trigger; the intervention
policy still owns the action budget and numeric limits. A fixed threshold can
also be configured with `.torch(max_grad_norm=...)`.

The clipping utility handles dense gradients and sparse COO/CSR/CSC/BSR/BSC
gradients without densifying. Sparse duplicate indices are coalesced when
measuring the logical gradient norm, while the original sparse gradient values
are scaled in place. Unsupported sparse layouts fail explicitly.

The threshold is saved in Torch sidecars and execution specs. Checkpoints written
before this field existed leave the caller's current threshold configuration in
place. Composite mutation rollback restores the backend threshold as well as the
graph and WeTrain state.

The Managed Torch capability profile exposes only actions with an execution
target. It rejects clipping when the actual PyTorch process group has more than
one rank, for FSDP or DeepSpeed, or when the runtime is otherwise distributed.
It also rejects KL, entropy and dataset-weight changes because Managed Torch has
no corresponding configured loss/dataset binding. Unsupported state-only writes
are not advertised as training effects.

## Validation

- A governed CPU `GradientClipAgent` update exactly matches an equivalent native
  PyTorch SGD step with clipping applied at the same step.
- Sparse `Embedding` updates with repeated indices match the manually coalesced
  native gradient and preserve the expected optimizer result.
- Checkpoint and execution-spec round trips retain the configured threshold;
  legacy checkpoints preserve the caller's current setting.
- A failing compound action restores the actual backend clipping threshold.
- A capability test reporting an initialized two-rank process group disables
  clipping.
- Focused Managed Torch unit tests and runtime/checkpoint integration tests pass
  under Python 3.10 and 3.11.
- The full Python 3.11 suite reports 1,861 passed and 59 skipped; the skipped
  cases require optional packages or hardware.
- Foreign endpoint verification reports 11 passed, 0 failed and 12 skipped for
  unavailable optional frameworks and dependencies.

## Limits

The native-equivalence checks are CPU-only. CUDA, multi-rank clipping, FSDP and
DeepSpeed clipping are not implemented or certified here. The change proves the
specified update semantics, not an improvement in final model quality. Foreign
training loops remain framework-owned and are not modified by this Managed Torch
path.
