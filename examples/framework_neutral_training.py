"""Real scalar SGD with no ML dependency; the external loop owns every update."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from wetrain import (
    AgentDecision,
    BaseAgent,
    EarlyStoppingAgent,
    Experiment,
    InterventionPolicy,
    LearningRateBinding,
    WarmupLRAgent,
)
from wetrain.testing import (
    BackendRecoveryEvidence,
    BackendStopEvidence,
    BackendTrainingEvidence,
    assert_backend_recovery_contract,
    assert_backend_stop_contract,
    assert_backend_update_contract,
)


def _binding(native: dict[str, float]) -> LearningRateBinding:
    return LearningRateBinding(
        read=lambda: native["learning_rate"],
        write=lambda value: native.update(learning_rate=value),
        target="scalar_sgd.learning_rate",
    )


def _capabilities(output_dir: Path):
    native = {"learning_rate": 0.1}
    experiment = (
        Experiment("scalar-contract-profile")
        .artifacts(output_dir)
        .optimizer("external-sgd", learning_rate=0.1)
        .goal(primary_metric="loss", max_steps=3)
    )
    adapter = experiment.foreign_adapter(learning_rate_binding=_binding(native))
    capabilities = adapter.capabilities()
    adapter.finish(status="stopped")
    return capabilities


def _run_scenario(output_dir: Path, *, mode: str) -> tuple[BackendTrainingEvidence, dict]:
    if mode not in {"native_baseline", "observe_only", "native_reference", "agent_controlled"}:
        raise ValueError(f"Unknown training scenario {mode!r}")
    native = {"weight": 1.0, "learning_rate": 0.1}
    adapter = None
    if mode in {"observe_only", "agent_controlled"}:
        experiment = (
            Experiment(f"scalar-{mode}")
            .artifacts(output_dir)
            .optimizer("external-sgd", learning_rate=0.1)
            .goal(primary_metric="loss", max_steps=3)
            .interventions(InterventionPolicy.learning_rate(max_calls=1, min_lr=0.001, max_lr=0.2))
        )
        if mode == "agent_controlled":
            experiment.agent(WarmupLRAgent(warmup_steps=1, target_lr=0.05))
        adapter = experiment.foreign_adapter(learning_rate_binding=_binding(native))
        adapter.distributed_sync = False

    losses: list[float] = []
    used_rates: list[float] = []
    for step in range(1, 4):
        if mode == "native_reference" and step == 2:
            native["learning_rate"] = 0.05
        # y = weight * x, x=1 and target=0: loss=weight**2, gradient=2*weight.
        loss = native["weight"] ** 2
        used_rates.append(native["learning_rate"])
        native["weight"] -= native["learning_rate"] * 2 * native["weight"]
        losses.append(loss)
        if adapter is not None:
            result = adapter.report_step(
                {"loss": loss},
                step=step,
                framework="python-scalar-sgd",
                run_agents=mode == "agent_controlled",
            )
            if result.should_stop:
                break
    if adapter is None:
        interventions: dict[str, int] = {}
        write_targets: list[str] = []
    else:
        interventions = dict(adapter.bridge.intervention_tracker.counts)
        write_targets = [item.target for item in adapter.applied]
        adapter.finish()
    evidence = BackendTrainingEvidence(
        model_state={"weight": native["weight"]},
        optimizer_state={},
        trajectory=losses,
        updates=len(losses),
        controls={"adjust_learning_rate": used_rates},
    )
    return evidence, {
        "weight": native["weight"],
        "used_learning_rates": used_rates,
        "interventions": interventions,
        "write_targets": write_targets,
    }


def verify_backend_conformance(output_dir: Path) -> dict[str, str]:
    """Exercise update, cooperative-stop and recovery gates on a native Python loop."""
    capabilities = _capabilities(output_dir / "profile")
    assert_backend_update_contract(
        capabilities,
        action="adjust_learning_rate",
        expected_control=[0.1, 0.05, 0.05],
        native_baseline=lambda: _run_scenario(output_dir / "baseline", mode="native_baseline")[0],
        observe_only=lambda: _run_scenario(output_dir / "observe-only", mode="observe_only")[0],
        native_reference=lambda: _run_scenario(output_dir / "reference", mode="native_reference")[0],
        agent_controlled=lambda: _run_scenario(output_dir / "agent", mode="agent_controlled")[0],
        values_equal=lambda actual, expected: actual == expected,
    )
    assert_backend_stop_contract(
        capabilities,
        expected_stop_step=3,
        native_reference=lambda: _run_stop_scenario(output_dir / "stop-reference", controlled=False),
        agent_controlled=lambda: _run_stop_scenario(output_dir / "stop-agent", controlled=True),
        values_equal=lambda actual, expected: actual == expected,
    )
    assert_backend_recovery_contract(
        capabilities,
        resumed_from_step=2,
        final_step=4,
        uninterrupted=lambda: _run_recovery_scenario(output_dir / "recovery-full"),
        interrupted_resumed=lambda: _run_resumed_scenario(output_dir / "recovery-resumed"),
        values_equal=lambda actual, expected: actual == expected,
    )
    return {"update": "passed", "stop": "passed", "recovery": "passed"}


def _run_stop_scenario(output_dir: Path, *, controlled: bool) -> BackendStopEvidence:
    native = {"weight": 1.0, "learning_rate": 0.1}
    adapter = None
    if controlled:
        experiment = (
            Experiment("scalar-stop-agent")
            .artifacts(output_dir)
            .optimizer("external-sgd", learning_rate=0.1)
            .goal(primary_metric="val_loss", direction="min", target=None, max_steps=6)
            .agent(EarlyStoppingAgent(metric="val_loss", patience=2, min_steps=1))
        )
        adapter = experiment.foreign_adapter(learning_rate_binding=_binding(native))
        adapter.distributed_sync = False

    losses: list[float] = []
    used_rates: list[float] = []
    stop_signal_steps: list[int] = []
    best_val_loss: float | None = None
    best_step = 0
    for step in range(1, 7):
        loss = native["weight"] ** 2
        used_rates.append(native["learning_rate"])
        native["weight"] -= native["learning_rate"] * 2 * native["weight"]
        losses.append(loss)
        should_stop = False
        if adapter is not None:
            result = adapter.report_step(
                {"loss": loss, "val_loss": 0.5},
                step=step,
                framework="python-scalar-sgd",
                save_checkpoint=False,
            )
            should_stop = result.should_stop
        else:
            # This is the external loop's own patience=2 reference policy.
            val_loss = 0.5
            if best_val_loss is None or val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step
            should_stop = step - best_step >= 2
        if should_stop:
            stop_signal_steps.append(step)
            break

    if adapter is not None:
        adapter.finish(status="stopped")
    return BackendStopEvidence(
        BackendTrainingEvidence(
            model_state={"weight": native["weight"]},
            optimizer_state={},
            trajectory=losses,
            updates=len(losses),
            controls={"adjust_learning_rate": used_rates},
        ),
        stop_signal_steps=tuple(stop_signal_steps),
    )


class _OneShotScalarLRAgent(BaseAgent):
    """Small stateful Agent used to exercise sidecar save and restoration."""

    name = "framework-neutral-recovery-lr-agent"

    def __init__(self) -> None:
        self.done = False
        self._set_checkpoint_config({"learning_rate": 0.05})

    def decide(self, graph, state):
        if self.done or state.step != 1:
            return None
        return AgentDecision(
            "adjust_learning_rate",
            "exercise the framework-neutral native-control checkpoint",
            {"learning_rate": 0.05},
        )

    def apply(self, graph, mutations, decision):
        mutations.set_learning_rate(decision.payload["learning_rate"])
        self.done = True

    def checkpoint_state(self):
        return {"done": self.done}

    def validate_checkpoint_state(self, state):
        if not isinstance(state, dict) or set(state) != {"done"} or type(state["done"]) is not bool:
            raise ValueError("invalid framework-neutral recovery Agent state")

    def load_checkpoint_state(self, state):
        self.validate_checkpoint_state(state)
        self.done = state["done"]


def _recovery_adapter(output_dir: Path, native: dict[str, float], agent: _OneShotScalarLRAgent):
    experiment = (
        Experiment("scalar-recovery")
        .artifacts(output_dir)
        .optimizer("external-sgd", learning_rate=0.1)
        .goal(primary_metric="loss", direction="min", target=None, max_steps=4)
        .interventions(
            InterventionPolicy.learning_rate(
                max_calls=1,
                cooldown_steps=0,
                min_lr=0.001,
                max_lr=0.2,
            )
        )
        .agent(agent)
    )
    adapter = experiment.foreign_adapter(learning_rate_binding=_binding(native))
    adapter.distributed_sync = False
    return adapter


def _apply_scalar_update(native: dict[str, float]) -> float:
    loss = native["weight"] ** 2
    native["weight"] -= native["learning_rate"] * 2 * native["weight"]
    return loss


def _training_evidence(native: dict[str, float], losses: list[float], used_rates: list[float]):
    return BackendTrainingEvidence(
        model_state={"weight": native["weight"]},
        optimizer_state={},
        trajectory=losses,
        updates=len(losses),
        controls={"adjust_learning_rate": used_rates},
    )


def _run_recovery_scenario(output_dir: Path) -> BackendRecoveryEvidence:
    native = {"weight": 1.0, "learning_rate": 0.1}
    agent = _OneShotScalarLRAgent()
    adapter = _recovery_adapter(output_dir, native, agent)
    losses: list[float] = []
    used_rates: list[float] = []
    for step in range(1, 5):
        used_rates.append(native["learning_rate"])
        loss = _apply_scalar_update(native)
        losses.append(loss)
        adapter.report_step(
            {"loss": loss},
            step=step,
            learning_rate=native["learning_rate"],
            framework="python-scalar-sgd",
            save_checkpoint=False,
        )
    evidence = BackendRecoveryEvidence(
        _training_evidence(native, losses, used_rates),
        agent_state=agent.checkpoint_state(),
        governance_state=adapter.bridge.intervention_tracker.to_dict(),
    )
    adapter.finish()
    return evidence


def _run_resumed_scenario(output_dir: Path) -> BackendRecoveryEvidence:
    checkpoint_step = 2
    native_checkpoint_path = output_dir / "native-checkpoint.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    native = {"weight": 1.0, "learning_rate": 0.1}
    agent = _OneShotScalarLRAgent()
    adapter = _recovery_adapter(output_dir / "artifacts", native, agent)
    losses: list[float] = []
    used_rates: list[float] = []
    for step in range(1, checkpoint_step + 1):
        used_rates.append(native["learning_rate"])
        loss = _apply_scalar_update(native)
        losses.append(loss)
        adapter.report_step(
            {"loss": loss},
            step=step,
            learning_rate=native["learning_rate"],
            framework="python-scalar-sgd",
            save_checkpoint=False,
        )
    adapter.publish_checkpoint(step=checkpoint_step, required=True)
    native_checkpoint_path.write_text(
        json.dumps({"step": checkpoint_step, "native": native}, sort_keys=True),
        encoding="utf-8",
    )
    adapter.finish(status="stopped")

    native_payload = json.loads(native_checkpoint_path.read_text(encoding="utf-8"))
    if native_payload.get("step") != checkpoint_step or not isinstance(native_payload.get("native"), dict):
        raise AssertionError("framework-native scalar checkpoint is invalid")
    native = dict(native_payload["native"])
    native_checkpoint_loaded = True

    agent = _OneShotScalarLRAgent()
    adapter = _recovery_adapter(output_dir / "artifacts", native, agent)
    adapter.restore_checkpoint(step=checkpoint_step)
    sidecar_loaded = (
        adapter.bridge.state.step == checkpoint_step
        and agent.done
        and adapter.bridge.intervention_tracker.counts == {"adjust_learning_rate": 1}
    )
    adapter.restore_native_controls()
    if native["learning_rate"] != 0.05:
        raise AssertionError("restored WeTrain LR was not applied to the native scalar loop")

    for step in range(checkpoint_step + 1, 5):
        used_rates.append(native["learning_rate"])
        loss = _apply_scalar_update(native)
        losses.append(loss)
        adapter.report_step(
            {"loss": loss},
            step=step,
            learning_rate=native["learning_rate"],
            framework="python-scalar-sgd",
            save_checkpoint=False,
        )
    evidence = BackendRecoveryEvidence(
        _training_evidence(native, losses, used_rates),
        agent_state=agent.checkpoint_state(),
        governance_state=adapter.bridge.intervention_tracker.to_dict(),
        resumed_from_step=checkpoint_step,
        native_checkpoint_loaded=native_checkpoint_loaded,
        wetrain_sidecar_loaded=sidecar_loaded,
    )
    adapter.finish()
    return evidence


def train(output_dir: Path, *, controlled: bool) -> dict:
    mode = "agent_controlled" if controlled else "native_baseline"
    _, summary = _run_scenario(output_dir, mode=mode)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", "--root", type=Path, default=Path("artifacts/framework-neutral"))
    args = parser.parse_args()
    conformance = verify_backend_conformance(args.output_dir / "conformance")
    print(json.dumps({"native": train(args.output_dir, controlled=False),
                      "agent": train(args.output_dir, controlled=True),
                      "conformance": conformance}, indent=2))


if __name__ == "__main__":
    main()
