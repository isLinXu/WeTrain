# Foreign Native Control Bindings — 2026-11-14

## Finding

Foreign loops had an explicit read/write/readback binding for learning rate,
while common non-LR controls depended on a mutable trainer argument or a
write-only hook. Those paths could expose fewer controls than the framework
actually supports, and could not verify a setter's effect before checkpoint
publication.

## Change

`NativeControlBinding` adds a framework-neutral read/write/readback contract for
`adjust_max_grad_norm`, `adjust_kl_coefficient`, `adjust_entropy_coefficient`,
`adjust_scheduler_gamma`, `set_data_curriculum` and `set_hard_sample_weight`.
Bindings declare a concrete target, appear in the live capability profile, and
are available through `Experiment.foreign_adapter(control_bindings=...)` or
`ForeignTrainerAdapter.register_control_binding(...)`. The current value enters
the structured optimization or data state on every observation. Learning rate
keeps its specialized binding and optimizer-group semantics.

For `adjust_scheduler_gamma`, an external capability provider can now execute
the common mutation without a Managed Torch scheduler object; the foreign
adapter owns the native write and verifies it through the binding. Failed,
non-finite or mismatched readback latches foreign recovery and prevents
checkpoint publication.

Distributed foreign adapters now compare live bound values across ranks before
observing or deciding. A read error or divergent value fails the control step on
all reachable ranks before any decision is applied.

## Validation

- A no-ML scalar training loop changes its bound max-gradient threshold through
  a governed `GradientClipAgent`; the next native update exactly matches the
  corresponding clipped reference trajectory.
- A no-op native setter fails readback, latches recovery and blocks checkpoint
  publication.
- A bound scheduler gamma executes through the common `MutationProvider` path.
- Two-process CPU Gloo tests verify equal values continue and divergent values
  fail closed on both ranks.
- Foreign capability, mutation, protocol and integration tests pass under Python
  3.10 and 3.11; Ruff reports no issues.
- The full Python 3.11 suite reports 1,867 passed and 59 skipped. The foreign
  endpoint verifier reports 11 passed, 0 failed and 12 optional-dependency skips.

## Limits

The training-trajectory test uses an analytic scalar loop, not a named third-party
trainer. The binding only proves that a declared native value was written and
read back; the external framework must consume it at its native update boundary.
This does not certify every listed action in every framework, GPU/NCCL behavior,
or any improvement in model quality. Model-family and real framework coverage
remain open in the acceptance plan.
