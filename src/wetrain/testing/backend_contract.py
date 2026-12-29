"""Reusable native-equivalence checks for third-party training backends."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from ..governance import canonical_action
from ..governance.capabilities import BackendCapabilities


@dataclass(frozen=True, slots=True)
class BackendTrainingEvidence:
    """Small-run evidence returned by an integration conformance scenario.

    ``trajectory`` should include the observations needed to detect data-order,
    metric, or RNG divergence. ``controls`` records values consumed by native
    updates, not merely values written by a callback.
    """

    model_state: Any
    optimizer_state: Any
    trajectory: Any
    updates: int
    controls: Mapping[str, Any]

    def __post_init__(self) -> None:
        if type(self.updates) is not int or self.updates < 0:
            raise ValueError("updates must be a non-negative integer")
        if not isinstance(self.controls, Mapping):
            raise TypeError("controls must map canonical actions to consumed values")
        normalized: dict[str, Any] = {}
        for action, value in self.controls.items():
            if not isinstance(action, str) or not action:
                raise ValueError("control action names must be non-empty strings")
            canonical = canonical_action(action)
            if canonical in normalized:
                raise ValueError(f"duplicate control evidence for canonical action {canonical!r}")
            normalized[canonical] = value
        object.__setattr__(self, "controls", normalized)


RunScenario = Callable[[], BackendTrainingEvidence]
ValueComparator = Callable[[Any, Any], bool]


@dataclass(frozen=True, slots=True)
class BackendStopEvidence:
    """Evidence that a native loop consumed WeTrain's cooperative stop signal.

    ``stop_signal_steps`` uses one-based native update numbers and records every
    step at which the integration observed and acted on a stop request.
    """

    training: BackendTrainingEvidence
    stop_signal_steps: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.training, BackendTrainingEvidence):
            raise TypeError("training must be BackendTrainingEvidence")
        try:
            steps = tuple(self.stop_signal_steps)
        except TypeError as exc:
            raise TypeError("stop_signal_steps must be a sequence of positive step numbers") from exc
        if any(type(step) is not int or step <= 0 for step in steps):
            raise ValueError("stop_signal_steps must contain positive one-based integers")
        object.__setattr__(self, "stop_signal_steps", steps)


StopScenario = Callable[[], BackendStopEvidence]


@dataclass(frozen=True, slots=True)
class BackendRecoveryEvidence:
    """Evidence returned by an uninterrupted or recovered native training run.

    Training evidence covers the complete run from its original initialization.
    Recovery scenarios also report the restored WeTrain state snapshots so the
    conformance check can compare Agent and governance state after continuation.
    """

    training: BackendTrainingEvidence
    agent_state: Any = None
    governance_state: Any = None
    resumed_from_step: int | None = None
    native_checkpoint_loaded: bool = False
    wetrain_sidecar_loaded: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.training, BackendTrainingEvidence):
            raise TypeError("training must be BackendTrainingEvidence")
        if self.resumed_from_step is not None and (
            type(self.resumed_from_step) is not int or self.resumed_from_step <= 0
        ):
            raise ValueError("resumed_from_step must be a positive one-based integer or None")
        if type(self.native_checkpoint_loaded) is not bool:
            raise TypeError("native_checkpoint_loaded must be a boolean")
        if type(self.wetrain_sidecar_loaded) is not bool:
            raise TypeError("wetrain_sidecar_loaded must be a boolean")


RecoveryScenario = Callable[[], BackendRecoveryEvidence]


def assert_backend_update_contract(
    capabilities: BackendCapabilities,
    *,
    action: str,
    expected_control: Any,
    native_baseline: RunScenario,
    observe_only: RunScenario,
    native_reference: RunScenario,
    agent_controlled: RunScenario,
    values_equal: ValueComparator,
) -> None:
    """Check no-op equivalence and a governed native update for one action.

    Each scenario must construct a fresh, deterministic, tiny training run:

    * ``native_baseline`` runs the framework without WeTrain.
    * ``observe_only`` attaches WeTrain but has no mutating Agent.
    * ``native_reference`` manually applies the intended control in the native loop.
    * ``agent_controlled`` uses the real WeTrain adapter, Agent and governance.

    The supplied comparator should support the framework's model and optimizer
    state types (for example, ``torch.testing.assert_close`` wrapped as a bool).
    The native reference must also change at least one training-evidence field
    (model state, optimizer state, or trajectory) relative to the baseline. This
    prevents a control value being reported as consumed when the chosen workload
    is insensitive to it. This helper checks update semantics; use
    :func:`assert_backend_stop_contract` for cooperative stop propagation.
    Use :func:`assert_backend_recovery_contract` to compare framework-native
    checkpoint plus WeTrain sidecar recovery against an uninterrupted run.
    """
    if not isinstance(capabilities, BackendCapabilities):
        raise TypeError("capabilities must be BackendCapabilities")
    if not callable(values_equal):
        raise TypeError("values_equal must be a comparator returning bool")
    capabilities.require_complete_contract()
    action = canonical_action(action)
    capabilities.require(action)

    baseline = _run("native_baseline", native_baseline)
    observed = _run("observe_only", observe_only)
    _assert_runs_equal("native baseline vs observe-only", baseline, observed, values_equal)

    reference = _run("native_reference", native_reference)
    controlled = _run("agent_controlled", agent_controlled)
    _assert_runs_equal("native reference vs Agent-controlled", reference, controlled, values_equal)

    if action not in baseline.controls:
        raise AssertionError(f"native_baseline did not report consumed control {action!r}")
    if action not in reference.controls:
        raise AssertionError(f"native_reference did not report consumed control {action!r}")
    if action not in controlled.controls:
        raise AssertionError(f"agent_controlled did not report consumed control {action!r}")
    if _equal(values_equal, baseline.controls[action], expected_control):
        raise AssertionError(f"expected_control does not change native {action!r} from the baseline")
    if all(
        _equal(values_equal, getattr(reference, field), getattr(baseline, field))
        for field in ("model_state", "optimizer_state", "trajectory")
    ):
        raise AssertionError(
            f"native_reference did not change training evidence from native_baseline "
            f"after applying {action!r}"
        )
    _assert_equal(
        "native_reference consumed control",
        reference.controls[action],
        expected_control,
        values_equal,
    )
    _assert_equal(
        "agent_controlled consumed control",
        controlled.controls[action],
        expected_control,
        values_equal,
    )


def assert_backend_stop_contract(
    capabilities: BackendCapabilities,
    *,
    expected_stop_step: int,
    native_reference: StopScenario,
    agent_controlled: StopScenario,
    values_equal: ValueComparator,
) -> None:
    """Check that a native loop honors a cooperative stop at the exact step.

    Each fresh scenario returns ``BackendStopEvidence``. The native reference
    stops according to its own policy, while the Agent-controlled integration
    must propagate ``should_stop`` into its framework-owned loop. Both runs must
    signal stop after and complete exactly ``expected_stop_step`` native updates,
    then match model, optimizer, trajectory and consumed-control evidence.
    """
    if not isinstance(capabilities, BackendCapabilities):
        raise TypeError("capabilities must be BackendCapabilities")
    if type(expected_stop_step) is not int or expected_stop_step <= 0:
        raise ValueError("expected_stop_step must be a positive one-based integer")
    if not callable(values_equal):
        raise TypeError("values_equal must be a comparator returning bool")
    capabilities.require_complete_contract()
    capabilities.require("stop_training")

    reference = _run_stop("native_reference", native_reference)
    controlled = _run_stop("agent_controlled", agent_controlled)
    expected_signals = (expected_stop_step,)
    for name, run in (("native_reference", reference), ("agent_controlled", controlled)):
        if run.stop_signal_steps != expected_signals:
            raise AssertionError(
                f"{name} stop signals differ: expected {expected_signals}, got {run.stop_signal_steps}"
            )
        if run.training.updates != expected_stop_step:
            raise AssertionError(
                f"{name} completed {run.training.updates} native updates; "
                f"expected exactly {expected_stop_step} before stopping"
            )

    _assert_runs_equal(
        "native reference vs Agent-controlled",
        reference.training,
        controlled.training,
        values_equal,
    )


def assert_backend_recovery_contract(
    capabilities: BackendCapabilities,
    *,
    resumed_from_step: int,
    final_step: int,
    uninterrupted: RecoveryScenario,
    interrupted_resumed: RecoveryScenario,
    values_equal: ValueComparator,
) -> None:
    """Compare a native checkpoint + WeTrain sidecar resume with a full run.

    Each factory must create a fresh deterministic run and return complete-run
    evidence through ``final_step``. The resumed scenario must stop after
    ``resumed_from_step``, tear down and recreate the native trainer and WeTrain
    adapter, load both checkpoints, then continue. Its evidence must include
    final Agent and governance state snapshots. This helper requires a
    framework-owned native checkpoint; native formats and loaders remain owned
    by each framework-specific scenario.
    """
    if not isinstance(capabilities, BackendCapabilities):
        raise TypeError("capabilities must be BackendCapabilities")
    if type(resumed_from_step) is not int or resumed_from_step <= 0:
        raise ValueError("resumed_from_step must be a positive one-based integer")
    if type(final_step) is not int or final_step <= resumed_from_step:
        raise ValueError("final_step must be greater than resumed_from_step")
    if not callable(values_equal):
        raise TypeError("values_equal must be a comparator returning bool")
    capabilities.require_complete_contract()
    if capabilities.checkpoint_owner != "framework":
        raise ValueError("backend recovery conformance requires a framework-owned native checkpoint")

    reference = _run_recovery("uninterrupted", uninterrupted)
    resumed = _run_recovery("interrupted_resumed", interrupted_resumed)
    if reference.resumed_from_step is not None:
        raise AssertionError("uninterrupted must not resume from a checkpoint")
    if reference.native_checkpoint_loaded or reference.wetrain_sidecar_loaded:
        raise AssertionError("uninterrupted must not report checkpoint restoration")
    if resumed.resumed_from_step != resumed_from_step:
        raise AssertionError(
            f"interrupted_resumed resumed from step {resumed.resumed_from_step}; "
            f"expected {resumed_from_step}"
        )
    if not resumed.native_checkpoint_loaded:
        raise AssertionError("interrupted_resumed did not load the framework-native checkpoint")
    if not resumed.wetrain_sidecar_loaded:
        raise AssertionError("interrupted_resumed did not load the matching WeTrain sidecar")
    for name, run in (("uninterrupted", reference), ("interrupted_resumed", resumed)):
        if run.training.updates != final_step:
            raise AssertionError(
                f"{name} completed {run.training.updates} native updates; expected {final_step}"
            )
        if run.agent_state is None:
            raise AssertionError(f"{name} did not report Agent state evidence")
        if run.governance_state is None:
            raise AssertionError(f"{name} did not report governance state evidence")

    _assert_runs_equal("uninterrupted vs interrupted-resumed", reference.training, resumed.training, values_equal)
    _assert_equal("uninterrupted vs interrupted-resumed Agent state", resumed.agent_state, reference.agent_state,
                  values_equal)
    _assert_equal("uninterrupted vs interrupted-resumed governance state", resumed.governance_state,
                  reference.governance_state, values_equal)


def _run(name: str, scenario: RunScenario) -> BackendTrainingEvidence:
    if not callable(scenario):
        raise TypeError(f"{name} must be a zero-argument scenario")
    evidence = scenario()
    if not isinstance(evidence, BackendTrainingEvidence):
        raise TypeError(f"{name} must return BackendTrainingEvidence")
    if evidence.updates == 0:
        raise AssertionError(f"{name} completed no native training updates")
    return evidence


def _run_stop(name: str, scenario: StopScenario) -> BackendStopEvidence:
    if not callable(scenario):
        raise TypeError(f"{name} must be a zero-argument scenario")
    evidence = scenario()
    if not isinstance(evidence, BackendStopEvidence):
        raise TypeError(f"{name} must return BackendStopEvidence")
    if evidence.training.updates == 0:
        raise AssertionError(f"{name} completed no native training updates")
    return evidence


def _run_recovery(name: str, scenario: RecoveryScenario) -> BackendRecoveryEvidence:
    if not callable(scenario):
        raise TypeError(f"{name} must be a zero-argument scenario")
    evidence = scenario()
    if not isinstance(evidence, BackendRecoveryEvidence):
        raise TypeError(f"{name} must return BackendRecoveryEvidence")
    if evidence.training.updates == 0:
        raise AssertionError(f"{name} completed no native training updates")
    return evidence


def _assert_runs_equal(
    label: str,
    expected: BackendTrainingEvidence,
    actual: BackendTrainingEvidence,
    values_equal: ValueComparator,
) -> None:
    for field in ("model_state", "optimizer_state", "trajectory", "controls"):
        _assert_equal(f"{label} {field}", getattr(actual, field), getattr(expected, field), values_equal)
    if actual.updates != expected.updates:
        raise AssertionError(
            f"{label} update counts differ: expected {expected.updates}, got {actual.updates}"
        )


def _assert_equal(label: str, actual: Any, expected: Any, values_equal: ValueComparator) -> None:
    if not _equal(values_equal, actual, expected):
        raise AssertionError(f"{label} differs")


def _equal(values_equal: ValueComparator, actual: Any, expected: Any) -> bool:
    try:
        return bool(values_equal(actual, expected))
    except Exception as exc:  # noqa: BLE001
        raise AssertionError("values_equal raised while comparing training evidence") from exc
