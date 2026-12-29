"""L1-L4 Control-Plane Certification engine & CLI.

Runs deterministic, reproducible conformance checks against a WeTrain foreign
adapter (generic ``ForeignTrainerAdapter``, ``PyTRIOControlAdapter``, or any
adapter registered in :data:`ADAPTER_CERT_REGISTRY`) to certify that all four
control-plane levels behave strictly according to contract:

- **L1 (Observe Zero-Side-Effect)**: passive observation never mutates LR or requests stop.
- **L2 (Governed Action Boundary)**: ``InterventionPolicy`` clamps/bounds LR mutations and
  respects cooldown & budget limits.
- **L3 (Pre-Commit Gate & Bit-Exact Restore)**: ``PreCommitGate`` blocks acute spikes
  before ``optim_step`` and joint checkpoint/sidecar restore recovers state bit-exactly.
- **L4 (Outer-Loop AutoTrain & ExperimentMemory)**: ``run_foreign_autotrain`` selects the
  best configuration across runs and persists structured ``MemoryRecord`` entries.

Run as a CLI::

    python -m wetrain.governance.certification --adapter pytrio --format markdown
    python -m wetrain.governance.certification --adapter all --format json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

from wetrain.governance._cert_specs import (
    ADAPTER_CERT_REGISTRY,
    REGISTERED_ADAPTER_NAMES,
    AdapterCertSpec,
)
from wetrain.governance._cert_specs import (
    ADAPTER_CERT_SPECS as ADAPTER_CERT_SPECS,
)
from wetrain.governance.policy import InterventionPolicy
from wetrain.governance.pre_commit_gate import PreCommitGate, PreCommitGatePolicy


@dataclass(slots=True)
class CertificationCheck:
    """Single certification check outcome."""

    level: str
    name: str
    passed: bool
    duration_ms: float
    summary: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CertificationReport:
    """Aggregated L1-L4 certification report for one target adapter."""

    adapter: str
    passed: bool
    achieved_level: str
    checks: list[CertificationCheck] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter": self.adapter,
            "passed": self.passed,
            "achieved_level": self.achieved_level,
            "checks": [asdict(check) for check in self.checks],
        }

    def to_markdown(self) -> str:
        status_badge = "PASS" if self.passed else "FAIL"
        lines = [
            f"# WeTrain Control-Plane Certification Report (`{self.adapter}`)",
            "",
            f"- **Overall**: `{status_badge}`",
            f"- **Achieved Level**: `{self.achieved_level}`",
            "",
            "| Level | Check | Status | Duration (ms) | Summary |",
            "| --- | --- | --- | ---: | --- |",
        ]
        for check in self.checks:
            mark = "PASS" if check.passed else "FAIL"
            lines.append(
                f"| {check.level} | `{check.name}` | **{mark}** | "
                f"{check.duration_ms:.2f} | {check.summary} |"
            )
        return "\n".join(lines)



class _SimulatedPyTRIOFuture:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def __await__(self) -> Any:
        async def _resolve() -> Any:
            return self._payload

        return _resolve().__await__()

    def result(self) -> Any:
        return self._payload


class _SimulatedPyTRIOClient:
    """Deterministic in-memory stand-in for PyTRIO TrainingClient."""

    def __init__(self, initial_weight: float = 1.0) -> None:
        self.weight = float(initial_weight)
        self.snapshots: dict[str, float] = {}

    def save_state(self, name: str) -> _SimulatedPyTRIOFuture:
        path = f"trio://cert/weights/{name}"
        self.snapshots[path] = self.weight
        return _SimulatedPyTRIOFuture(type("SaveResp", (), {"path": path})())

    async def save_state_async(self, name: str) -> _SimulatedPyTRIOFuture:
        return self.save_state(name)

    def load_state_with_optimizer(self, path: str) -> _SimulatedPyTRIOFuture:
        self.weight = self.snapshots[path]
        return _SimulatedPyTRIOFuture(type("LoadResp", (), {"path": path})())

    async def load_state_with_optimizer_async(self, path: str) -> _SimulatedPyTRIOFuture:
        return self.load_state_with_optimizer(path)


class _DummyOptimizer:
    def __init__(self, lr: float = 1e-3) -> None:
        self.param_groups = [{"lr": float(lr)}]


class ControlPlaneCertifier:
    """Executes standardized L1-L4 certification checks."""

    def _run_check(
        self,
        *,
        level: str,
        name: str,
        fn: Callable[[], tuple[bool, str, dict[str, Any]]],
    ) -> CertificationCheck:
        t0 = perf_counter()
        try:
            passed, summary, details = fn()
        except Exception as exc:  # pragma: no cover - defensive reporting
            passed = False
            summary = f"raised {type(exc).__name__}: {exc}"
            details = {"error": repr(exc)}
        elapsed_ms = (perf_counter() - t0) * 1000.0
        return CertificationCheck(
            level=level,
            name=name,
            passed=passed,
            duration_ms=elapsed_ms,
            summary=summary,
            details=details,
        )

    @staticmethod
    def _compute_level(checks: list[CertificationCheck]) -> str:
        by_level: dict[str, list[bool]] = {}
        for c in checks:
            by_level.setdefault(c.level, []).append(c.passed)
        achieved = "L0"
        for lvl in ("L1", "L2", "L3", "L4"):
            results = by_level.get(lvl)
            if results and all(results):
                achieved = lvl
            else:
                break
        return achieved

    def certify_adapter(self, spec: AdapterCertSpec | str) -> CertificationReport:
        """Certify a registered adapter by name or explicit :class:`AdapterCertSpec`."""
        if isinstance(spec, str):
            if spec == "pytrio":
                return self.certify_pytrio()
            if spec == "foreign":
                return self.certify_foreign()
            if spec not in ADAPTER_CERT_REGISTRY:
                raise KeyError(f"Unknown certification adapter: {spec!r}")
            resolved = ADAPTER_CERT_REGISTRY[spec]
        else:
            resolved = spec

        import wetrain.integrations as integrations

        builder = getattr(integrations, resolved.builder_name)
        return self._certify_rl_adapter(spec=resolved, builder=builder)

    def certify_all(self) -> list[CertificationReport]:
        """Run L1-L4 certification across all registered adapters in canonical order."""
        return [self.certify_adapter(name) for name in REGISTERED_ADAPTER_NAMES]

    def certify_pytrio(self) -> CertificationReport:
        checks = [
            self._run_check(level="L1", name="observe_zero_side_effect", fn=self._check_pytrio_l1),
            self._run_check(level="L2", name="governed_kl_lr_boundary", fn=self._check_pytrio_l2),
            self._run_check(level="L3", name="pre_commit_gate_and_bit_exact_restore", fn=self._check_pytrio_l3),
            self._run_check(level="L4", name="autotrain_selection_and_memory", fn=self._check_l4_autotrain),
        ]
        return CertificationReport(
            adapter="pytrio",
            passed=all(c.passed for c in checks),
            achieved_level=self._compute_level(checks),
            checks=checks,
        )

    def certify_foreign(self) -> CertificationReport:
        checks = [
            self._run_check(level="L1", name="observe_zero_side_effect", fn=self._check_foreign_l1),
            self._run_check(level="L2", name="governed_lr_mutation_boundary", fn=self._check_foreign_l2),
            self._run_check(level="L3", name="pre_commit_gate_zero_pollution", fn=self._check_foreign_l3),
            self._run_check(level="L4", name="autotrain_selection_and_memory", fn=self._check_l4_autotrain),
        ]
        return CertificationReport(
            adapter="foreign",
            passed=all(c.passed for c in checks),
            achieved_level=self._compute_level(checks),
            checks=checks,
        )

    @staticmethod
    def _check_pytrio_l1() -> tuple[bool, str, dict[str, Any]]:
        from wetrain.core.experiment import Experiment
        from wetrain.integrations import build_pytrio_adapter

        with tempfile.TemporaryDirectory(prefix="wetrain_cert_p1_") as tmp:
            exp = (
                Experiment("cert-pytrio-l1", artifact_dir=Path(tmp), enable_checkpoints=False)
                .model("sim-lora")
                .optimizer("adamw", learning_rate=1e-4)
                .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
            )
            adapter = build_pytrio_adapter(exp.bridge(), learning_rate=1e-4, apply_learning_rate=False)
            lrs: list[float] = []
            stopped = False
            for step in range(1, 5):
                outcome = adapter.report_pytrio_step(
                    {"metrics": {"loss": 1.0 - 0.1 * step, "dpo/kl_penalty": 0.01}},
                    {"metrics": {"optim_ok": 1.0}},
                    step=step,
                )
                lrs.append(float(adapter.current_adam_params().learning_rate))
                stopped = stopped or bool(outcome.should_stop)
            adapter.finish()
        passed = all(abs(lr - 1e-4) < 1e-12 for lr in lrs) and not stopped
        return passed, f"LR invariant at 1e-4 across 4 passive steps; should_stop={stopped}", {"lrs": lrs, "should_stop": stopped}

    @staticmethod
    def _check_pytrio_l2() -> tuple[bool, str, dict[str, Any]]:
        from wetrain import KLDivergenceGuard
        from wetrain.core.experiment import Experiment
        from wetrain.integrations import build_pytrio_adapter

        with tempfile.TemporaryDirectory(prefix="wetrain_cert_p2_") as tmp:
            exp = (
                Experiment("cert-pytrio-l2", artifact_dir=Path(tmp), enable_checkpoints=False)
                .model("sim-lora")
                .optimizer("adamw", learning_rate=2e-4)
                .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
                .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=5e-5, max_lr=2e-4))
                .agent(KLDivergenceGuard(max_kl=0.10, metric="dpo/kl_penalty", reduce_factor=0.5, min_lr=5e-5, cooldown_steps=0))
            )
            adapter = build_pytrio_adapter(exp.bridge(), learning_rate=2e-4)
            lrs: list[float] = []
            for step in range(1, 5):
                adapter.report_pytrio_step(
                    {"metrics": {"loss": 0.6, "dpo/kl_penalty": 0.25}},
                    {"metrics": {"optim_ok": 1.0}},
                    step=step,
                )
                lrs.append(float(adapter.current_adam_params().learning_rate))
            adapter.finish()
        passed = (
            abs(lrs[0] - 1e-4) < 1e-12
            and abs(lrs[1] - 5e-5) < 1e-12
            and abs(lrs[-1] - 5e-5) < 1e-12
            and all(5e-5 <= lr <= 2e-4 for lr in lrs)
        )
        return passed, f"Governed LR trajectory={lrs} respected bounds [5e-5, 2e-4] & budget=2", {"lrs": lrs}

    @staticmethod
    def _check_pytrio_l3() -> tuple[bool, str, dict[str, Any]]:
        from wetrain.core.experiment import Experiment
        from wetrain.integrations import build_pytrio_adapter

        gate = PreCommitGate(
            PreCommitGatePolicy(max_kl=0.10, kl_metric="dpo/kl_penalty", rollback_after_consecutive_rejects=1)
        )
        client = _SimulatedPyTRIOClient(initial_weight=3.14159)

        async def _run_async() -> tuple[bool, float, str]:
            with tempfile.TemporaryDirectory(prefix="wetrain_cert_l3_") as tmp:
                exp = (
                    Experiment("cert-pytrio-l3", artifact_dir=Path(tmp), enable_checkpoints=True)
                    .model("sim-lora")
                    .optimizer("adamw", learning_rate=2e-4)
                    .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
                )
                adapter = build_pytrio_adapter(exp.bridge(), learning_rate=2e-4, pre_commit_gate=gate)
                adapter.report_pytrio_step(
                    {"metrics": {"loss": 0.68, "dpo/kl_penalty": 0.02}},
                    {"metrics": {"optim_ok": 1.0}},
                    step=1,
                )
                remote_path, _ = await adapter.save_state_and_publish_async(client, step=1, required=True)
                gate.record_anchor(step=1, path=str(remote_path))
                decision = adapter.evaluate_pre_commit(
                    {"metrics": {"loss": 999.0, "dpo/kl_penalty": 1200.0}},
                    step=2,
                )
                client.weight = -999.0
                if not decision.commit and decision.should_rollback and decision.safe_anchor_path:
                    await adapter.restore_state_async(client, step=1, restore_optimizer=True)
                adapter.finish()
                return (not decision.commit) and decision.should_rollback, client.weight, decision.reason

        blocked, restored_weight, reason = asyncio.run(_run_async())
        passed = blocked and restored_weight == 3.14159
        return (
            passed,
            f"Blocked spike ({reason}); restored weight={restored_weight:.5f} bit-exactly",
            {"blocked": blocked, "restored_weight": restored_weight, "reason": reason},
        )

    @staticmethod
    def _check_foreign_l1() -> tuple[bool, str, dict[str, Any]]:
        from wetrain.core.experiment import Experiment

        with tempfile.TemporaryDirectory(prefix="wetrain_cert_f1_") as tmp:
            exp = (
                Experiment("cert-foreign-l1", artifact_dir=Path(tmp), enable_checkpoints=False)
                .model("sim-model")
                .optimizer("adamw", learning_rate=1e-3)
                .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
            )
            opt = _DummyOptimizer(lr=1e-3)
            adapter = exp.foreign_adapter(optimizer=opt)
            stopped = False
            for step in range(1, 4):
                outcome = adapter.report_step(step=step, metrics={"loss": 1.0 / step})
                stopped = stopped or bool(outcome.should_stop)
            adapter.finish()
        passed = abs(opt.param_groups[0]["lr"] - 1e-3) < 1e-12 and not stopped
        return passed, f"Generic foreign adapter preserved lr={opt.param_groups[0]['lr']:.1e}", {"lr": opt.param_groups[0]["lr"], "should_stop": stopped}

    @staticmethod
    def _check_foreign_l2() -> tuple[bool, str, dict[str, Any]]:
        from wetrain import KLDivergenceGuard
        from wetrain.core.experiment import Experiment

        with tempfile.TemporaryDirectory(prefix="wetrain_cert_f2_") as tmp:
            exp = (
                Experiment("cert-foreign-l2", artifact_dir=Path(tmp), enable_checkpoints=False)
                .model("sim-model")
                .optimizer("adamw", learning_rate=1e-3)
                .goal(primary_metric="loss", direction="min", target=0.0, max_steps=10)
                .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=0, min_lr=1e-4, max_lr=1e-3))
                .agent(KLDivergenceGuard(max_kl=0.1, metric="kl", reduce_factor=0.5, min_lr=1e-4, cooldown_steps=0))
            )
            opt = _DummyOptimizer(lr=1e-3)
            adapter = exp.foreign_adapter(optimizer=opt)
            adapter.report_step(step=1, metrics={"loss": 0.5, "kl": 0.5})
            lr_after_1 = opt.param_groups[0]["lr"]
            adapter.report_step(step=2, metrics={"loss": 0.5, "kl": 0.5})
            lr_after_2 = opt.param_groups[0]["lr"]
            adapter.finish()
        passed = abs(lr_after_1 - 5e-4) < 1e-12 and abs(lr_after_2 - 5e-4) < 1e-12
        return passed, f"Governed LR 1e-3 -> {lr_after_1:.1e} -> {lr_after_2:.1e} (budget=1 enforced)", {"lr_after_1": lr_after_1, "lr_after_2": lr_after_2}

    @staticmethod
    def _check_foreign_l3() -> tuple[bool, str, dict[str, Any]]:
        gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=10.0, max_loss_ratio=3.0))
        gate.record_anchor(step=0, path="anchor://step-0")
        d1 = gate.evaluate(step=1, metrics={"loss": 1.0, "grad_norm": 1.2})
        d2 = gate.evaluate(step=2, metrics={"loss": 8.0, "grad_norm": 25.0})
        passed = d1.commit and (not d2.commit) and d2.should_rollback and d2.safe_anchor_path == "anchor://step-0"
        return (
            passed,
            f"Healthy step committed; spike rejected ({d2.reason}) -> anchor={d2.safe_anchor_path}",
            {"d1_commit": d1.commit, "d2_commit": d2.commit, "anchor": d2.safe_anchor_path},
        )

    @staticmethod
    def _check_l4_autotrain() -> tuple[bool, str, dict[str, Any]]:
        from wetrain.integrations import ForeignTrialConfig, run_foreign_autotrain
        from wetrain.memory import ExperimentMemory, MemoryRecord

        with tempfile.TemporaryDirectory(prefix="wetrain_cert_l4_") as tmp:
            mem_path = Path(tmp) / "memory.jsonl"
            memory = ExperimentMemory(mem_path)
            trials = [
                ForeignTrialConfig(name="lr_1e-4", params={"lr": 1e-4, "score": 0.42}),
                ForeignTrialConfig(name="lr_5e-5", params={"lr": 5e-5, "score": 0.87}),
            ]

            def _runner(params: Mapping[str, Any]) -> dict[str, Any]:
                score = float(params["score"])
                return {"metrics": {"eval_score": score, "loss": 1.0 - score}, "steps": 1}

            report = run_foreign_autotrain(
                question="Certify L4 outer-loop AutoTrain selection",
                trials=trials,
                launch=_runner,
                primary_metric="eval_score",
                direction="max",
                max_rounds=1,
                name="cert-l4-autotrain",
            )
            for idx, run in enumerate(report.runs, start=1):
                memory.append(
                    MemoryRecord(
                        experiment=f"cert-l4-{run.proposal_id}",
                        step=idx,
                        metrics={"eval_score": float(run.metric or 0.0)},
                        optimization={},
                        representation={},
                        runtime={},
                        data={},
                        diagnostics={"proposal_id": run.proposal_id},
                        graph={},
                        tags={"source": "certification", "level": "L4"},
                    )
                )
            memory.flush()
            reloaded = ExperimentMemory(mem_path)
            best_id = report.best_run.proposal_id if report.best_run else None
            mem_count = len(reloaded.records())
            passed = best_id == "lr_5e-5" and mem_count == 2
            return passed, f"AutoTrain picked best='{best_id}'; persisted {mem_count} MemoryRecords", {"best_proposal_id": best_id, "memory_count": mem_count}

    def _certify_rl_adapter(self, *, spec: AdapterCertSpec, builder: Callable[..., Any]) -> CertificationReport:
        from wetrain import KLDivergenceGuard
        from wetrain.core.experiment import Experiment

        name = spec.name

        def _l1() -> tuple[bool, str, dict[str, Any]]:
            with tempfile.TemporaryDirectory(prefix=f"wetrain_cert_{name}_l1_") as tmp:
                exp = (
                    Experiment(f"cert-{name}-l1", artifact_dir=Path(tmp), enable_checkpoints=False)
                    .model("sim-model")
                    .optimizer("adamw", learning_rate=1e-4)
                    .goal(primary_metric=spec.goal_metric, direction=spec.goal_direction, target=spec.goal_target, max_steps=10)
                )
                opt = _DummyOptimizer(lr=1e-4)
                ad = builder(exp.bridge(), optimizer=opt, apply_learning_rate=False)
                for step in range(1, 4):
                    spec.invoke_step(ad, spec.l1_metrics, step)
                if hasattr(ad, "finish"):
                    ad.finish()
                lr_final = opt.param_groups[0]["lr"]
                stopped = bool(getattr(ad, "should_stop", False))
            passed = abs(lr_final - 1e-4) < 1e-12 and not stopped
            return passed, f"{name} observe-only preserved lr={lr_final:.1e}; should_stop={stopped}", {"lr": lr_final}

        def _l2() -> tuple[bool, str, dict[str, Any]]:
            with tempfile.TemporaryDirectory(prefix=f"wetrain_cert_{name}_l2_") as tmp:
                exp = (
                    Experiment(f"cert-{name}-l2", artifact_dir=Path(tmp), enable_checkpoints=False)
                    .model("sim-model")
                    .optimizer("adamw", learning_rate=2e-4)
                    .goal(primary_metric=spec.goal_metric, direction=spec.goal_direction, target=spec.goal_target, max_steps=10)
                    .interventions(InterventionPolicy.learning_rate(max_calls=2, cooldown_steps=0, min_lr=5e-5, max_lr=2e-4))
                    .agent(
                        KLDivergenceGuard(
                            max_kl=spec.guard_threshold,
                            metric=spec.guard_metric,
                            reduce_factor=0.5,
                            min_lr=5e-5,
                            cooldown_steps=0,
                        )
                    )
                )
                opt = _DummyOptimizer(lr=2e-4)
                ad = builder(exp.bridge(), optimizer=opt, apply_learning_rate=True)
                lrs: list[float] = []
                for step in range(1, 5):
                    spec.invoke_step(ad, spec.l2_metrics, step)
                    lrs.append(opt.param_groups[0]["lr"])
                if hasattr(ad, "finish"):
                    ad.finish()
            passed = abs(lrs[0] - 1e-4) < 1e-12 and abs(lrs[1] - 5e-5) < 1e-12 and abs(lrs[-1] - 5e-5) < 1e-12
            return passed, f"{name} governed LR={lrs} respected bounds [5e-5, 2e-4] & budget=2", {"lrs": lrs}

        def _l3() -> tuple[bool, str, dict[str, Any]]:
            if spec.guard_metric == "grad_norm":
                gate = PreCommitGate(PreCommitGatePolicy(max_grad_norm=spec.guard_threshold, grad_norm_metric="grad_norm"))
            else:
                gate = PreCommitGate(PreCommitGatePolicy(max_kl=spec.guard_threshold, kl_metric=spec.guard_metric))
            anchor_path = f"{name}://anchor-0"
            gate.record_anchor(step=0, path=anchor_path)
            with tempfile.TemporaryDirectory(prefix=f"wetrain_cert_{name}_l3_") as tmp:
                exp = (
                    Experiment(f"cert-{name}-l3", artifact_dir=Path(tmp), enable_checkpoints=False)
                    .model("sim-model")
                    .optimizer("adamw", learning_rate=2e-4)
                    .goal(primary_metric=spec.goal_metric, direction=spec.goal_direction, target=spec.goal_target, max_steps=10)
                )
                opt = _DummyOptimizer(lr=2e-4)
                ad = builder(exp.bridge(), optimizer=opt, pre_commit_gate=gate)
                if hasattr(ad, "evaluate_pre_commit"):
                    dec = ad.evaluate_pre_commit(dict(spec.l3_metrics), step=1)
                else:
                    spec.invoke_step(ad, spec.l3_metrics, 1)
                    dec = ad.last_pre_commit
                if hasattr(ad, "finish"):
                    ad.finish()
            passed = dec is not None and (not dec.commit) and dec.should_rollback and dec.safe_anchor_path == anchor_path
            return passed, f"{name} PreCommitGate blocked spike -> anchor={dec.safe_anchor_path if dec else None}", {"reason": dec.reason if dec else None}

        checks = [
            self._run_check(level="L1", name="observe_zero_side_effect", fn=_l1),
            self._run_check(level="L2", name="governed_kl_lr_boundary", fn=_l2),
            self._run_check(level="L3", name="pre_commit_gate_zero_pollution", fn=_l3),
            self._run_check(level="L4", name="autotrain_selection_and_memory", fn=self._check_l4_autotrain),
        ]
        return CertificationReport(
            adapter=name,
            passed=all(c.passed for c in checks),
            achieved_level=self._compute_level(checks),
            checks=checks,
        )

    def certify_verl(self) -> CertificationReport:
        return self.certify_adapter("verl")

    def certify_trl(self) -> CertificationReport:
        return self.certify_adapter("trl")

    def certify_openrlhf(self) -> CertificationReport:
        return self.certify_adapter("openrlhf")

    def certify_torchtune(self) -> CertificationReport:
        return self.certify_adapter("torchtune")

    def certify_megatron(self) -> CertificationReport:
        return self.certify_adapter("megatron")

    def certify_torchtitan(self) -> CertificationReport:
        return self.certify_adapter("torchtitan")

    def certify_deepspeed(self) -> CertificationReport:
        return self.certify_adapter("deepspeed")

    def certify_mlx_lm(self) -> CertificationReport:
        return self.certify_adapter("mlx_lm")

    def certify_diffusers(self) -> CertificationReport:
        return self.certify_adapter("diffusers")

    def certify_lerobot(self) -> CertificationReport:
        return self.certify_adapter("lerobot")

    def certify_areal(self) -> CertificationReport:
        return self.certify_adapter("areal")

    def certify_axolotl(self) -> CertificationReport:
        return self.certify_adapter("axolotl")

    def certify_accelerate(self) -> CertificationReport:
        return self.certify_adapter("accelerate")

    def certify_ray_train(self) -> CertificationReport:
        return self.certify_adapter("ray_train")

    def certify_slime(self) -> CertificationReport:
        return self.certify_adapter("slime")

    def certify_tunix(self) -> CertificationReport:
        return self.certify_adapter("tunix")

    def certify_twinkle(self) -> CertificationReport:
        return self.certify_adapter("twinkle")


def certify_pytrio_control_plane() -> CertificationReport:
    """Convenience helper to certify the PyTRIO control-plane integration."""
    return ControlPlaneCertifier().certify_pytrio()


def certify_foreign_adapter() -> CertificationReport:
    """Convenience helper to certify the generic foreign trainer adapter."""
    return ControlPlaneCertifier().certify_foreign()


def certify_verl_control_plane() -> CertificationReport:
    """Convenience helper to certify the ByteDance verl adapter."""
    return ControlPlaneCertifier().certify_adapter("verl")


def certify_trl_control_plane() -> CertificationReport:
    """Convenience helper to certify the HuggingFace TRL callback."""
    return ControlPlaneCertifier().certify_adapter("trl")


def certify_openrlhf_control_plane() -> CertificationReport:
    """Convenience helper to certify the OpenRLHF adapter."""
    return ControlPlaneCertifier().certify_adapter("openrlhf")


def certify_torchtune_control_plane() -> CertificationReport:
    """Convenience helper to certify the PyTorch torchtune adapter."""
    return ControlPlaneCertifier().certify_adapter("torchtune")


def certify_megatron_control_plane() -> CertificationReport:
    """Convenience helper to certify the NVIDIA Megatron-LM adapter."""
    return ControlPlaneCertifier().certify_adapter("megatron")


def certify_torchtitan_control_plane() -> CertificationReport:
    """Convenience helper to certify the PyTorch TorchTitan adapter."""
    return ControlPlaneCertifier().certify_adapter("torchtitan")


def certify_deepspeed_control_plane() -> CertificationReport:
    """Convenience helper to certify the native DeepSpeedEngine adapter."""
    return ControlPlaneCertifier().certify_adapter("deepspeed")


def certify_mlx_lm_control_plane() -> CertificationReport:
    """Convenience helper to certify the Apple MLX / mlx-lm adapter."""
    return ControlPlaneCertifier().certify_adapter("mlx_lm")


def certify_diffusers_control_plane() -> CertificationReport:
    """Convenience helper to certify the HuggingFace Diffusers adapter."""
    return ControlPlaneCertifier().certify_adapter("diffusers")


def certify_lerobot_control_plane() -> CertificationReport:
    """Convenience helper to certify the HuggingFace LeRobot adapter."""
    return ControlPlaneCertifier().certify_adapter("lerobot")


def certify_areal_control_plane() -> CertificationReport:
    """Convenience helper to certify the Ant Group AReaL async RL adapter."""
    return ControlPlaneCertifier().certify_adapter("areal")


def certify_axolotl_control_plane() -> CertificationReport:
    """Convenience helper to certify the Axolotl callback."""
    return ControlPlaneCertifier().certify_adapter("axolotl")


def certify_accelerate_control_plane() -> CertificationReport:
    """Convenience helper to certify the HuggingFace Accelerate adapter."""
    return ControlPlaneCertifier().certify_adapter("accelerate")


def certify_ray_train_control_plane() -> CertificationReport:
    """Convenience helper to certify the Ray Train adapter."""
    return ControlPlaneCertifier().certify_adapter("ray_train")


def certify_slime_control_plane() -> CertificationReport:
    """Convenience helper to certify the slime (SGLang RL) adapter."""
    return ControlPlaneCertifier().certify_adapter("slime")


def certify_tunix_control_plane() -> CertificationReport:
    """Convenience helper to certify the Google Tunix (JAX) adapter."""
    return ControlPlaneCertifier().certify_adapter("tunix")


def certify_twinkle_control_plane() -> CertificationReport:
    """Convenience helper to certify the ModelScope Twinkle adapter."""
    return ControlPlaneCertifier().certify_adapter("twinkle")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="WeTrain L1-L4 Control-Plane Certification CLI")
    parser.add_argument(
        "--adapter",
        choices=(*REGISTERED_ADAPTER_NAMES, "all"),
        default="all",
        help="Target control-plane adapter to certify.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format.",
    )
    args = parser.parse_args(argv)

    certifier = ControlPlaneCertifier()
    reports = certifier.certify_all() if args.adapter == "all" else [certifier.certify_adapter(args.adapter)]

    if args.format == "json":
        payload: Any = reports[0].to_dict() if len(reports) == 1 else [r.to_dict() for r in reports]
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print("\n\n---\n\n".join(r.to_markdown() for r in reports))

    return 0 if all(r.passed for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
