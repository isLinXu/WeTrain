---
name: wetrain
description: >-
  Develop, integrate, debug, and verify the WeTrain agent-native training
  control plane. Use when working in the WeTrain repo, adding foreign-framework
  adapters (HF/YOLO/Unsloth/MS-Swift/LLaMA-Factory), writing agents/bridges,
  designing interventions/governance, running demos/tests, or explaining WeTrain
  architecture. Triggers: WeTrain, ForeignTrainerAdapter, TorchExperiment,
  GenericTrainingBridge, AdaptiveLRAgent, observe_step, InterventionPolicy.
---

# WeTrain

WeTrain is an **Agent-Native Training Control Plane**, not a Trainer replacement.
Foreign frameworks own the step loop / distributed engine / native checkpoints;
WeTrain observes, governs interventions, remembers, and rolls back safely.

## First principles (non-negotiable)

1. **Do not fork** YOLO / HF Trainer / Unsloth / MS-Swift / Lightning into WeTrain's inner loop.
2. Prefer **Bridge / ForeignTrainerAdapter** for external frameworks; use **TorchExperiment** only when WeTrain owns the loop.
3. Safe default write-back is **learning rate only**. Broader mutations need governance + explicit design.
4. Native framework checkpoints remain **source of truth**; WeTrain sidecars are complementary.
5. Agents never receive the full Runtime — they mutate via `MutationProvider`.
6. Read-only hooks receive detached state/goal snapshots; writes go through narrow `MutationProvider` methods.
7. Reply in **中文** unless the user writes in English.

## Quick orientation

| Need | Start here |
|------|------------|
| Product positioning | `README.zh-CN.md`, `docs/WeTrain = Agent-native Training OS.md` |
| External integration | `docs/integration-guide.md` |
| API surface | `docs/API_REFERENCE.md` |
| Package code | `src/wetrain/` |
| Foreign adapters | `src/wetrain/integrations/` |
| Built-in agents | `src/wetrain/agents/` (`StageMachineAgent` for multi-phase LR) |
| Demos | `examples/` |
| Verify foreign endpoints | `scripts/verify_foreign_trainers.py` |
| Dev gate | `scripts/validate_dev.py` |

Load deeper detail only when needed:
- [reference.md](reference.md) — architecture map, key types, file layout
- [recipes.md](recipes.md) — copy-paste integration recipes + verify commands

## Decision tree

```
User wants WeTrain + training framework?
├─ WeTrain owns the loop? → TorchExperiment / Experiment.run
└─ Framework owns the loop? → Experiment.bridge() / foreign_adapter()
     ├─ Raw PyTorch loop → PyTorchLoopAdapter / ForeignTrainerAdapter.report_step
     ├─ Keras 3 `Model.fit()` → build_keras_callback
     ├─ HF / TRL / LLaMA-Factory → build_hf_trainer_callback / build_llamafactory_callback
     ├─ PyTorch Lightning → build_lightning_callback (native checkpoint + exact sidecar resume)
     ├─ Ultralytics YOLO → build_yolo_adapter + attach_yolo_callbacks
     ├─ Unsloth → build_unsloth_callback / attach_unsloth_callback
     ├─ MS-Swift → build_ms_swift_callback / register_ms_swift_callback
     └─ Trial-level HPO only → run_foreign_autotrain (outer loop)
```

## Workflow for code changes

1. **Classify the change**: core runtime / agent / governance / integration / docs / demo / test.
2. **Read the nearest existing pattern** before inventing a new abstraction.
3. **Keep adapters thin**: observe metrics → bridge → optional safe LR sync → honor `should_stop`.
4. **Add/adjust tests** under `tests/unit/` or `tests/integration/`.
5. **Smoke**:
   ```bash
   PYTHONPATH=src .venv/bin/python -c "import wetrain; print(wetrain.__version__)"
   .venv/bin/python -m pytest tests/unit/test_foreign_adapters.py -q
   # when touching integrations:
   .venv/bin/python scripts/verify_foreign_trainers.py
   ```
6. **Do not commit/push** unless the user explicitly asks.

## User-directed ablation studies

When the user wants to understand what helps, hurts or transfers, translate the research brief into an `AblationStudy`. Capture the metric and its direction, baseline, factors to change, conditions to hold fixed, paired seeds, practical effect threshold and available run budget. State any assumptions. Each alternative changes one factor relative to the baseline within its condition. Use explicit additional conditions to investigate interactions.

1. Write falsifiable conditional predictions with `AblationPrediction`: the premise, matching conditions, change and expected practical outcome. Mark hypotheses derived after seeing evidence as follow-ups and lock their design before collecting new scores.
2. Inspect `study.plan()` before training. Use `study.run(runner)` with the caller's framework or `study.analyze(runs)` to reuse matching evidence. Keep the data split, budget, initialization and batch order paired. Record actual changes and failed runs in the runner metadata.
3. Use `render_ablation_markdown(result)` to report beneficial, harmful, small and unresolved effects. Examine the individual pairs, competing explanations and observed intervention traces. Distinguish a failed prediction from an underpowered comparison and state the scope of the conclusions.

A worked natural-language request and two real experiments are in `docs/WeTrain_ABLATION_REASONING_2026-11-20.md`. The executable structured request is `examples/gas_ablation_request.json`.

## Hard constraints

### MUST
- Set `goal(...)` + `InterventionPolicy` when agents may mutate LR.
- Pass `optimizer=` (or bind later) if LR write-back is expected.
- Check `result.should_stop` / trainer stop flags after each observe.
- Use `strict_distributed=True` only when multi-process init is guaranteed.
- Prefer `PYTHONPATH=src` or editable install; never assume global `wetrain` without either.
- Keep public exports wired through `src/wetrain/__init__.py` / `integrations/__init__.py`.

### MUST NOT
- Replace Ultralytics/HF/Unsloth/Swift training loops with WeTrain step loops.
- Apply arbitrary graph mutations onto foreign trainers without a write-back contract.
- Claim multi-GPU / DeepSpeed Stage 2/3 production readiness without evidence.
- Commit secrets, `.dumate/`, `.workbuddy/`, or large downloaded weights.
- Add purple-dashboard UI fluff when the task is training-control logic.

## Agent design checklist

When adding/changing a WeTrain Agent:

- [ ] Implements `observe → decide → apply` with clear no-op paths
- [ ] Decisions are budgeted via `InterventionPolicy` (max_calls, cooldown, bounds)
- [ ] `apply` uses `MutationProvider`, not private runtime guts
- [ ] Stop / recovery / report state changes use `request_stop` / `mark_recovered` / `set_report`; never assign `mutations.state`
- [ ] Conflicts / refusals emit timeline events
- [ ] Unit test covers decide + governance rejection
- [ ] Demo or doc snippet shows wiring on `Experiment.agent(...)`
- [ ] Multi-phase LR policies prefer `StageMachineAgent` over stacking Warmup+AdaptiveLR on the same resource
- [ ] Cross-agent strategy state uses `publish_shared` / `SharedAgentBus` (not direct agent references)

## Multi-phase LR policy

```python
from wetrain import Experiment, InterventionPolicy, StageMachineAgent

Experiment("fsm")
  .interventions(InterventionPolicy.learning_rate(max_calls=12, cooldown_steps=2, min_lr=1e-6, max_lr=1e-2))
  .agent(StageMachineAgent(warmup_steps=50, plateau_patience=5, aggressive_factor=0.25))
```

Phases: `warmup → plateau_watch → aggressive_reduce → recover` (see `diagnostics["stage_machine"]`).
Demo: `PYTHONPATH=src python examples/stage_machine_agent_demo.py`

## Integration checklist

When adding a foreign framework adapter:

- [ ] Lives under `src/wetrain/integrations/`
- [ ] Reuses `ForeignTrainerAdapter` or shared HF callback core when possible
- [ ] Simulated demo works **without** optional heavy deps
- [ ] Optional `--real` / register path fails gracefully with install hint
- [ ] Unit + (if feasible) integration tests
- [ ] Export + `docs/integration-guide.md` recipe updated
- [ ] When native resume is covered, pair the framework checkpoint with the exact WeTrain sidecar step
- [ ] Distributed backends used by `RuntimeCore` implement the public `DistributedCheckpointCoordinator` protocol and synchronize rank-zero publication results
- [ ] `scripts/verify_foreign_trainers.py` covers the path

## Debugging cheatsheet

| Symptom | Likely cause | Action |
|---------|--------------|--------|
| `No module named wetrain` | missing editable install / PYTHONPATH | `pip install -e .` or `PYTHONPATH=src` |
| Agents never change LR | no policy / no optimizer bind / cooldown | set `InterventionPolicy.learning_rate`, pass optimizer |
| Foreign train ignores stop | not checking `should_stop` | propagate stop to framework flags |
| Dist falls back to 1 process | no `init_method` / soft fallback | supply init or `strict_distributed=True` |
| HF demo hangs on Hub | network | use offline tiny model path in demos |
| YOLO/Unsloth/Swift skipped | optional dep missing | install dep; re-run verify script |

## Response style for WeTrain tasks

- Lead with the architectural choice (managed loop vs bridge).
- Prefer concrete file paths and minimal code.
- State honestly what is simulated vs real-framework verified.
- Keep answers concise in 中文; expand only when asked.
