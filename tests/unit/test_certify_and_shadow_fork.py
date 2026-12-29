"""Unit tests for L1-L4 ControlPlaneCertifier and ShadowForkOrchestrator."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from wetrain.governance import (
    ControlPlaneCertifier,
    certify_foreign_adapter,
    certify_pytrio_control_plane,
)
from wetrain.governance.certification import main as certify_main
from wetrain.memory import ExperimentMemory
from wetrain.orchestration.shadow_fork import ShadowBranchSpec, ShadowForkOrchestrator


def test_certify_pytrio_reaches_l4() -> None:
    report = certify_pytrio_control_plane()
    assert report.passed is True
    assert report.achieved_level == "L4"
    assert [c.level for c in report.checks] == ["L1", "L2", "L3", "L4"]
    md = report.to_markdown()
    assert "PASS" in md
    assert "L4" in md


def test_certify_foreign_reaches_l4() -> None:
    report = certify_foreign_adapter()
    assert report.passed is True
    assert report.achieved_level == "L4"
    payload = report.to_dict()
    assert payload["adapter"] == "foreign"
    assert len(payload["checks"]) == 4


def test_certify_cli_json_output(capsys: Any) -> None:
    rc = certify_main(["--adapter", "all", "--format", "json"])
    assert rc == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert isinstance(parsed, list)
    assert len(parsed) == 19
    assert {item["adapter"] for item in parsed} == {
        "pytrio",
        "verl",
        "trl",
        "openrlhf",
        "torchtune",
        "megatron",
        "torchtitan",
        "deepspeed",
        "mlx_lm",
        "diffusers",
        "lerobot",
        "areal",
        "axolotl",
        "accelerate",
        "ray_train",
        "slime",
        "tunix",
        "twinkle",
        "foreign",
    }
    assert all(item["passed"] is True and item["achieved_level"] == "L4" for item in parsed)


def test_shadow_fork_filters_constraints_and_persists_memory(tmp_path: Path) -> None:
    memory = ExperimentMemory(tmp_path / "shadow_mem.json")
    orchestrator = ShadowForkOrchestrator(
        objective_metric="margin",
        objective_mode="maximize",
        constraints={"kl_penalty": ("<=", 0.10)},
        memory=memory,
    )
    branches = [
        ShadowBranchSpec(name="aggressive_2e-4", config={"lr": 2e-4}),
        ShadowBranchSpec(name="balanced_5e-5", config={"lr": 5e-5}),
        ShadowBranchSpec(name="conservative_1e-5", config={"lr": 1e-5}),
        ShadowBranchSpec(name="broken_nan", config={"lr": 1e-2}),
    ]

    def _runner(anchor: str, spec: ShadowBranchSpec) -> dict[str, Any]:
        assert anchor == "trio://run/weights/anchor-1"
        if spec.name == "aggressive_2e-4":
            return {"metrics": {"margin": 0.45, "kl_penalty": 25.0}}
        if spec.name == "balanced_5e-5":
            return {"metrics": {"margin": 0.14, "kl_penalty": 0.04}, "checkpoint_path": "trio://b2"}
        if spec.name == "conservative_1e-5":
            return {"metrics": {"margin": 0.03, "kl_penalty": 0.01}, "checkpoint_path": "trio://b3"}
        return {"metrics": {"margin": float("nan"), "kl_penalty": 0.0}}

    decision = orchestrator.run(
        anchor_path="trio://run/weights/anchor-1",
        branches=branches,
        branch_runner=_runner,
    )
    assert decision.winner is not None
    assert decision.winner.name == "balanced_5e-5"
    assert decision.winner.checkpoint_path == "trio://b2"
    rejected = [b for b in decision.branches if not b.feasible]
    assert {b.name for b in rejected} == {"aggressive_2e-4", "broken_nan"}

    reloaded = ExperimentMemory(tmp_path / "shadow_mem.json")
    assert len(reloaded.records()) == 4


def test_shadow_fork_async_promotion_and_all_rejected_fallback() -> None:
    orchestrator = ShadowForkOrchestrator(
        objective_metric="ln_dpo_loss",
        objective_mode="minimize",
        constraints={"kl_penalty": ("<=", 0.10)},
    )
    branches = [
        ShadowBranchSpec(name="fast", config={"lr": 1e-4}),
        ShadowBranchSpec(name="safe", config={"lr": 3e-5}),
    ]

    async def _runner(anchor: str, spec: ShadowBranchSpec) -> dict[str, Any]:
        await asyncio.sleep(0.01)
        if spec.name == "fast":
            return {"metrics": {"ln_dpo_loss": 0.50, "kl_penalty": 0.25}, "handle": "h-fast"}
        return {"metrics": {"ln_dpo_loss": 0.64, "kl_penalty": 0.02}, "handle": "h-safe"}

    decision = asyncio.run(
        orchestrator.run_async(
            anchor_path="trio://anchor",
            branches=branches,
            branch_runner=_runner,
        )
    )
    assert decision.winner is not None
    assert decision.winner.name == "safe"
    assert decision.winner.handle == "h-safe"

    # When all branches fail constraints, winner must be None so main line keeps anchor.
    async def _all_bad(anchor: str, spec: ShadowBranchSpec) -> dict[str, Any]:
        del anchor, spec
        return {"metrics": {"ln_dpo_loss": 0.40, "kl_penalty": 9.9}}

    no_win = asyncio.run(
        orchestrator.run_async(
            anchor_path="trio://anchor",
            branches=branches,
            branch_runner=_all_bad,
        )
    )
    assert no_win.winner is None
    assert "keep anchor" in no_win.summary


def test_certifier_instance_reuse() -> None:
    certifier = ControlPlaneCertifier()
    r1 = certifier.certify_pytrio()
    r2 = certifier.certify_foreign()
    assert r1.passed and r2.passed
