"""Multi-seed effectiveness evidence from actual native PyTorch updates."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from math import isclose
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from wetrain import AdaptiveLRAgent, Experiment, InterventionPolicy
from wetrain.testing import BackendTrainingEvidence, assert_backend_update_contract

pytestmark = [pytest.mark.integration, pytest.mark.torch]

SEEDS = (13, 29, 47, 71, 101)
INITIAL_LR = 1.5
STEPS = 12
EXPECTED_AGENT_LRS = (INITIAL_LR, INITIAL_LR, INITIAL_LR, 0.75, *(0.375 for _ in range(STEPS - 4)))
_INPUTS = torch.tensor([[-1.0], [0.0], [1.0]])
_TARGETS = 2.0 * _INPUTS + 1.0


def _run(seed: int, root: Path, mode: str) -> tuple[BackendTrainingEvidence, dict[str, torch.Tensor], object | None]:
    torch.manual_seed(seed)
    model = nn.Linear(1, 1, bias=True)
    initial_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=INITIAL_LR)

    adapter = None
    if mode in {"observe", "agent"}:
        experiment = (
            Experiment(f"adaptive-lr-real-{seed}-{mode}")
            .artifacts(root)
            .optimizer("sgd", learning_rate=INITIAL_LR)
            .goal(primary_metric="loss", direction="min", max_steps=STEPS, target=None)
            .interventions(
                InterventionPolicy.learning_rate(
                    max_calls=2,
                    cooldown_steps=0,
                    min_lr=0.01,
                    max_lr=2.0,
                )
            )
        )
        if mode == "agent":
            experiment.agent(
                AdaptiveLRAgent(
                    patience=2,
                    window=3,
                    reduce_factor=0.5,
                    min_delta=0.0,
                    min_lr=0.01,
                )
            )
        adapter = experiment.foreign_adapter(optimizer=optimizer)

    training_losses: list[float] = []
    used_lrs: list[float] = []
    for step in range(1, STEPS + 1):
        if mode == "native_reference":
            optimizer.param_groups[0]["lr"] = EXPECTED_AGENT_LRS[step - 1]
        learning_rate = float(optimizer.param_groups[0]["lr"])
        used_lrs.append(learning_rate)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(_INPUTS), _TARGETS)
        loss.backward()
        optimizer.step()
        training_losses.append(float(loss.detach()))

        if adapter is not None:
            result = adapter.report_step(
                {"loss": training_losses[-1]},
                step=step,
                learning_rate=learning_rate,
                run_agents=mode == "agent",
                save_checkpoint=False,
            )
            assert result.should_stop is (step == STEPS)

    with torch.no_grad():
        final_eval_loss = float(nn.functional.mse_loss(model(_INPUTS), _TARGETS))
    optimizer_state = deepcopy(optimizer.state_dict())
    evidence = BackendTrainingEvidence(
        model_state={name: value.detach().clone() for name, value in model.state_dict().items()},
        optimizer_state=optimizer_state,
        trajectory={"training_loss": training_losses, "final_eval_loss": [final_eval_loss]},
        updates=len(training_losses),
        controls={"adjust_learning_rate": used_lrs},
    )
    if adapter is not None:
        adapter.finish()
    return evidence, initial_state, adapter


def _values_equal(left, right) -> bool:
    if torch.is_tensor(left) and torch.is_tensor(right):
        return bool(torch.allclose(left, right, rtol=1e-6, atol=1e-8))
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        return left.keys() == right.keys() and all(_values_equal(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(
            _values_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if isinstance(left, float) and isinstance(right, float):
        return isclose(left, right, rel_tol=1e-6, abs_tol=1e-8)
    return left == right


def test_adaptive_lr_improves_real_regression_updates_across_paired_seeds(tmp_path: Path) -> None:
    probe_model = nn.Linear(1, 1, bias=True)
    probe_optimizer = torch.optim.SGD(probe_model.parameters(), lr=INITIAL_LR)
    probe = (
        Experiment("adaptive-lr-real-contract-probe")
        .artifacts(tmp_path / "capability-probe")
        .optimizer("sgd", learning_rate=INITIAL_LR)
        .goal(primary_metric="loss", direction="min", max_steps=STEPS, target=None)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=2,
                cooldown_steps=0,
                min_lr=0.01,
                max_lr=2.0,
            )
        )
        .foreign_adapter(optimizer=probe_optimizer)
    )
    capabilities = probe.capabilities()
    probe.finish()

    per_seed_improvements: list[float] = []
    for seed in SEEDS:
        runs = {}

        def scenario(mode: str):
            def run() -> BackendTrainingEvidence:
                evidence, initial_state, adapter = _run(seed, tmp_path / f"seed-{seed}-{mode}", mode)
                runs[mode] = (evidence, initial_state, adapter)
                return evidence

            return run

        assert_backend_update_contract(
            capabilities,
            action="adjust_learning_rate",
            expected_control=list(EXPECTED_AGENT_LRS),
            native_baseline=scenario("baseline"),
            observe_only=scenario("observe"),
            native_reference=scenario("native_reference"),
            agent_controlled=scenario("agent"),
            values_equal=_values_equal,
        )

        baseline, baseline_initial, _ = runs["baseline"]
        observe_only, observe_initial, observe_adapter = runs["observe"]
        controlled, controlled_initial, agent_adapter = runs["agent"]
        native_reference, reference_initial, _ = runs["native_reference"]
        assert _values_equal(baseline_initial, observe_initial)
        assert _values_equal(baseline_initial, reference_initial)
        assert _values_equal(baseline_initial, controlled_initial)
        assert baseline.updates == observe_only.updates == native_reference.updates == controlled.updates == STEPS
        assert baseline.controls["adjust_learning_rate"] == [INITIAL_LR] * STEPS
        assert observe_adapter is not None
        assert observe_adapter.bridge.state.step == STEPS
        assert agent_adapter is not None
        assert agent_adapter.bridge.state.step == STEPS
        assert agent_adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 2}
        baseline_final = baseline.trajectory["final_eval_loss"][0]
        agent_final = controlled.trajectory["final_eval_loss"][0]
        assert 0.0 <= agent_final < baseline_final
        per_seed_improvements.append((baseline_final - agent_final) / abs(baseline_final))

    assert len(per_seed_improvements) == len(SEEDS)
    assert min(per_seed_improvements) > 0.999999
