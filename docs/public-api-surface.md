# Public API Surface and Flat-Module Shim Policy

> Status: active for the v0.6.x line. This document is a convergence policy, not a promise that every historically importable symbol is stable.

WeTrain's public API contract is intentionally narrower than the set of modules that happen to exist under `src/wetrain/`. The repository currently contains many flat compatibility modules created before the domain-package layout. This document defines which import paths are supported, which are frozen compatibility shims, and how they will be retired without breaking users silently.

## Supported API tiers

| Tier | Import surface | Compatibility expectation |
|---|---|---|
| **Stable user API** | Top-level `wetrain` symbols listed in `wetrain.__all__` and documented in `docs/API_REFERENCE.md` | Stable within a minor release line; breaking changes require an explicit migration note. |
| **Advanced extension API** | Documented symbols in domain packages such as `wetrain.core`, `wetrain.governance`, `wetrain.orchestration`, `wetrain.torch`, `wetrain.integrations`, `wetrain.memory`, and `wetrain.ops` | Intended for adapter authors and advanced integrations. Undocumented or underscore-prefixed symbols are not covered. |
| **Frozen compatibility surface** | Flat modules such as `wetrain.runtime`, `wetrain.experiment`, `wetrain.torch_backend`, and `wetrain.agent` | Kept only for existing integrations. Do not use in new code. No new symbols may be added to these modules. |
| **Private implementation** | Underscore-prefixed modules or symbols, even when re-exported by an old shim | No compatibility guarantee. They may move or disappear without a deprecation cycle. |

The important rule is simple:

```python
# Preferred user API
from wetrain import Experiment, InterventionPolicy, TrainingState

# Advanced adapter/extension API, when the top-level API is insufficient
from wetrain.torch.torch_backend import TorchRuntimeAdapter
from wetrain.governance.policy import InterventionRule

# Compatibility only; do not use in new code
from wetrain.experiment import Experiment
from wetrain.torch_backend import TorchRuntimeAdapter
```

## Flat-module inventory rule

As of v0.6.x there are 94 flat Python modules under `src/wetrain/` outside `__init__.py`, `__main__.py`, and `architecture_resolver.py`. All 94 are compatibility/internal modules, not the preferred long-term API. None of them should grow new implementation code.

`architecture_resolver.py` is the one remaining flat implementation module. It is treated as internal Torch backend machinery even though it currently lives at the package root; it is not part of the stable user API and should move under a domain package in a future structural migration.

Three flat files are additionally shadowed by same-named packages in normal import resolution:

- `src/wetrain/cli.py` is shadowed by `wetrain.cli/`
- `src/wetrain/dashboard.py` is shadowed by `wetrain.dashboard/`
- `src/wetrain/stability.py` is shadowed by `wetrain.stability/`

Those files are not reliable compatibility import paths and should be removed only after the broader shim migration is complete. They are retained now to avoid unnecessary disruption during the v0.6.x line.

## Canonical module families

| Flat compatibility family | Canonical family for new internal code | Examples |
|---|---|---|
| Core runtime/state/graph | `wetrain.core` | `wetrain.runtime` → `wetrain.core.runtime`; `wetrain.state` → `wetrain.core.state` |
| Governance and rollback | `wetrain.governance` | `wetrain.rollback` → `wetrain.governance.rollback`; `wetrain.action_contract` → `wetrain.governance.action_contract` |
| Agent orchestration | `wetrain.orchestration` | `wetrain.async_agent` → `wetrain.orchestration.async_agent`; `wetrain.agent_orchestrator` → `wetrain.orchestration.agent_orchestrator` |
| Built-in agents | `wetrain.agents` | `wetrain.agent` → `wetrain.agents` |
| Torch backend | `wetrain.torch` | `wetrain.torch_backend` → `wetrain.torch.torch_backend`; `wetrain.data_state` → `wetrain.torch.data_state` |
| Memory/artifacts/replay | `wetrain.memory` | `wetrain.artifacts` → `wetrain.memory.artifacts`; `wetrain.replay` → `wetrain.memory.replay` |
| Operations/spec/readiness | `wetrain.ops` | `wetrain.specs` → `wetrain.ops.specs`; `wetrain.readiness` → `wetrain.ops.readiness` |
| External framework adapters | `wetrain.integrations` | new adapter code must live here rather than in flat modules |

The top-level `wetrain` package remains the user-facing compatibility layer. It may continue to re-export canonical symbols even after flat implementation modules are removed.

`wetrain.backends` is now a frozen compatibility package, not a canonical implementation home. Importing it emits a `FutureWarning`; exports still work and preserve canonical object identity. New code should use the canonical homes below:

| Legacy `wetrain.backends` capability | Canonical home |
|---|---|
| `tracking` (`BaseTracker`, `WandBTracker`, `SwanLabTracker`, `TensorBoardTracker`, `TrackerHub`) | `wetrain.ops.tracking` |
| `multi_objective` (`ObjectiveSpec`, `ScalarizationStrategy`, `MultiObjectiveResult`, `MultiObjectiveOptimizer`) | `wetrain.ops.multi_objective` |
| `action_registry` (`ActionSpec`, `ActionRegistry`) | `wetrain.orchestration.action_registry` |
| `rl_loop` (`RewardFunction`, `ActionMapping`, `RLTrainingLoop`) | `wetrain.orchestration.rl_loop` |
| memory compression (`CompressedMemory`, `MemoryCompressor`) | `wetrain.memory.compression` |
| multi-GPU helpers (`MultiGPUConfig`, `FSDPSetupConfig`, `setup_ddp`, `setup_fsdp`, `cleanup_ddp`) | `wetrain.torch.multi_gpu` |
| Torch adapter/components/experiment/transport compatibility exports | `wetrain.torch` or the specific `wetrain.torch.*` implementation module |

The old package and its submodules remain non-breaking compatibility re-exports. They must not gain new implementation code or new exports.

## Private re-export freeze

Some old shims accidentally export underscore-prefixed implementation helpers, for example private Torch helper functions, `_RuntimeCore`, `_validate_json_value`, or internal async/distributed helpers. These names are **not public API**, even if importing them currently works.

The policy is:

1. Existing private re-exports are frozen for v0.6.x compatibility.
2. No shim may add any new underscore-prefixed export.
3. New code must not import these names through flat modules.
4. They may be removed from flat shims during the deprecation cycle after downstream usage has been audited.

`tests/unit/test_public_api_surface.py` machine-checks this freeze.

## Deprecation and removal plan

The migration must happen in stages because `wetrain.__init__.py` itself historically imported some flat shims. Emitting warnings before canonicalizing those internal imports would have spammed every user who simply ran `import wetrain`.

| Stage | Intended work | Compatibility behavior |
|---|---|---|
| **v0.6.x — freeze** | Document the tiers; machine-check that no new flat implementation modules, shim exports, or private re-exports are added. | No runtime warning yet; existing imports keep working. |
| **v0.7.x — canonicalize internals** | Change `wetrain.__init__.py`, tests, examples, and first-party integrations to import implementation types from canonical domain packages. | Flat-module imports still work, but first-party code no longer depends on them. |
| **v0.8.x — visible deprecation** | Add user-visible `FutureWarning` to reachable flat shims and migration notes mapping each module to its canonical target. | Imports still work; users get a clear warning and migration path. |
| **v0.9.x or later — removal evaluation** | Remove unused shims only after downstream feedback and usage audit. Shadowed dead files may be removed earlier if packaging/import tests prove no supported path depends on them. | Removal is a deliberate breaking change with release notes, not a silent cleanup. |

The exact minor-version timing may move, but the ordering must not: **freeze → canonicalize first-party imports → warn → evaluate removal**. `FutureWarning` is intentional for the warning stage: plain `DeprecationWarning` is often hidden from downstream library users, while this migration path needs to be visible to them.

Current repository status: the warning stage has been pulled into the current working tree ahead of the original versioned schedule. First-party `src/`, `tests/`, `examples/`, and `scripts/` code has been canonicalized. Direct imports of reachable flat compatibility shims emit a `FutureWarning` with the canonical replacement, and importing the legacy `wetrain.backends` package emits a `FutureWarning` directing users to the canonical domain packages. `tests/unit/test_public_api_surface.py` rejects new first-party flat-module or deprecated-backends imports outside a small allowlist of compatibility tests, verifies that importing `wetrain` or canonical modules does not warn, checks that warning targets preserve non-module shim exports by object identity, checks `wetrain.backends` export identity, and preserves the torch-free lightweight import boundary for non-Torch surfaces. This is still non-breaking: flat-module and `wetrain.backends` imports continue to work, and no compatibility module has been removed.

## Contribution rules

When adding or changing API code:

- Add new implementation code only in the appropriate domain package.
- Export user-facing symbols through `wetrain.__init__.py` only when they are intended to be stable and documented.
- Do not create a new flat `src/wetrain/<name>.py` module.
- Do not add new symbols to an existing flat shim.
- Do not export underscore-prefixed helpers from compatibility shims.
- If a canonical import path changes, update `docs/API_REFERENCE.md`, this document, and the machine checks together.
