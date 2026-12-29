#!/usr/bin/env python3
"""Batch-verify WeTrain foreign training integrations.

Runs offline demos + related unit/integration tests. Optional real deps
(Keras / ultralytics / unsloth / ms-swift / trl / deepspeed) are probed and reported
as skipped when absent — never treated as hard failures.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
ENV = {
    **os.environ,
    "PYTHONPATH": os.pathsep.join(
        value for value in (str(ROOT / "src"), os.environ.get("PYTHONPATH", "")) if value
    ),
}


@dataclass
class CheckResult:
    name: str
    kind: str
    status: str  # passed | failed | skipped
    detail: str = ""
    seconds: float = 0.0


@dataclass
class Report:
    results: list[CheckResult] = field(default_factory=list)

    def add(self, result: CheckResult) -> None:
        self.results.append(result)
        mark = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[result.status]
        print(f"[{mark}] {result.kind:12} {result.name} ({result.seconds:.1f}s) {result.detail}".rstrip())


def has_mod(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def missing_mods(*names: str) -> list[str]:
    return [name for name in names if not has_mod(name)]


def version_at_least(name: str, minimum: str) -> bool:
    try:
        installed = package_version(name)
    except PackageNotFoundError:
        return False

    from packaging.version import InvalidVersion, Version

    try:
        return Version(installed) >= Version(minimum)
    except InvalidVersion:
        return False


def hf_trainer_missing() -> list[str]:
    missing = missing_mods("torch", "transformers")
    if not has_mod("accelerate"):
        missing.append("accelerate")
    elif not version_at_least("accelerate", "1.1"):
        missing.append("accelerate>=1.1")
    return missing


def run_cmd(
    args: list[str], *, timeout: int = 180, cwd: str | Path = ROOT
) -> tuple[int, str, float]:
    import time

    start = time.monotonic()
    try:
        proc = subprocess.run(
            args,
            cwd=cwd,
            env=ENV,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        elapsed = time.monotonic() - start
        out = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, out[-4000:], elapsed
    except subprocess.TimeoutExpired as exc:
        elapsed = time.monotonic() - start
        return 124, f"timeout after {timeout}s\n{exc}", elapsed


def check_demo(
    report: Report,
    name: str,
    script: str,
    *,
    extra: list[str] | None = None,
    with_root: bool = True,
) -> None:
    with tempfile.TemporaryDirectory(prefix=f"wetrain-{name}-") as tmp:
        args = [PYTHON, str(ROOT / "examples" / script)]
        if with_root:
            args.extend(["--root", tmp])
        if extra:
            args.extend(extra)
        # Run every demo from its own temporary directory. Some examples do not
        # accept ``--root`` and otherwise write their default artifacts into the
        # repository (or reuse an existing user run).
        code, out, elapsed = run_cmd(args, timeout=600, cwd=tmp)
        if code == 0:
            report.add(CheckResult(name=name, kind="demo", status="passed", seconds=elapsed))
        else:
            tail = " | ".join(line.strip() for line in out.strip().splitlines()[-4:] if line.strip())
            report.add(CheckResult(name=name, kind="demo", status="failed", detail=tail, seconds=elapsed))


def check_pytest(report: Report, name: str, paths: list[str], *, timeout: int = 300) -> None:
    isolated_paths = [
        str(ROOT / value) if not value.startswith("-") and (ROOT / value).exists() else value
        for value in paths
    ]
    args = [PYTHON, "-m", "pytest", *isolated_paths, "-q", "--tb=line"]
    # A repository data folder such as ./datasets must not appear as a Python
    # namespace package and fool optional-dependency checks in HF integrations.
    with tempfile.TemporaryDirectory(prefix=f"wetrain-{name}-pytest-") as cwd:
        code, out, elapsed = run_cmd(args, timeout=timeout, cwd=cwd)
    if code == 0:
        summary = next((line for line in out.splitlines() if "passed" in line), "ok")
        report.add(CheckResult(name=name, kind="pytest", status="passed", detail=summary.strip(), seconds=elapsed))
    else:
        tail = " | ".join(line.strip() for line in out.strip().splitlines()[-6:] if line.strip())
        report.add(CheckResult(name=name, kind="pytest", status="failed", detail=tail, seconds=elapsed))


def check_import_api(report: Report) -> None:
    import time

    start = time.monotonic()
    code = """
from wetrain.integrations import (
    TrainingMonitor,
    attach,
    ForeignTrainerAdapter,
    PyTorchLoopAdapter,
    OptaxLoopAdapter,
    optax_learning_rate_binding,
    KerasWeTrainCallback,
    build_keras_callback,
    keras_learning_rate_binding,
    build_yolo_adapter,
    build_llamafactory_callback,
    build_unsloth_callback,
    build_ms_swift_callback,
    build_hf_trainer_callback,
    attach_unsloth_callback,
    attach_ms_swift_callback,
    register_ms_swift_callback,
    SWIFT_CALLBACK_KEY,
)
from wetrain import NativeActionBinding
print("ok", SWIFT_CALLBACK_KEY)
"""
    rc, out, _ = run_cmd([PYTHON, "-c", code], timeout=60)
    elapsed = time.monotonic() - start
    if rc == 0 and "ok wetrain" in out:
        report.add(CheckResult(name="public_api_imports", kind="import", status="passed", seconds=elapsed))
    else:
        report.add(CheckResult(name="public_api_imports", kind="import", status="failed", detail=out[-500:], seconds=elapsed))


def main() -> int:
    report = Report()
    print("=== WeTrain foreign training endpoint verification ===")
    print(
        "deps:",
        f"torch={'yes' if has_mod('torch') else 'no'}",
        f"transformers={'yes' if has_mod('transformers') else 'no'}",
        f"accelerate={'yes' if has_mod('accelerate') else 'no'}",
        f"pytorch_lightning={'yes' if has_mod('pytorch_lightning') else 'no'}",
        f"ultralytics={'yes' if has_mod('ultralytics') else 'no'}",
        f"unsloth={'yes' if has_mod('unsloth') else 'no'}",
        f"swift={'yes' if has_mod('swift') else 'no'}",
        f"trl={'yes' if has_mod('trl') else 'no'}",
        f"deepspeed={'yes' if has_mod('deepspeed') else 'no'}",
        f"jax={'yes' if has_mod('jax') else 'no'}",
        f"optax={'yes' if has_mod('optax') else 'no'}",
        f"keras={'yes' if has_mod('keras') else 'no'}",
        f"pytrio={'yes' if has_mod('pytrio') else 'no'}",
    )
    print()

    check_import_api(report)
    check_pytest(report, "unit_keras_adapter", ["tests/unit/test_keras_adapter.py"])
    check_pytest(
        report,
        "unit_pytrio_adapter",
        [
            "tests/unit/test_pytrio_adapter.py",
            "tests/unit/test_pytrio_conformance.py",
            "tests/unit/test_pytrio_autotrain.py",
        ],
    )

    # Always-on offline demos
    check_demo(report, "framework_neutral_scalar_sgd", "framework_neutral_training.py")
    check_demo(report, "pytorch_foreign", "foreign_adapter_demo.py", with_root=False)
    check_demo(report, "keras_simulated", "keras_wetrain_demo.py")
    check_demo(report, "yolo_simulated", "yolo_wetrain_demo.py")
    check_demo(report, "yolo_autotrain_simulated", "yolo_autotrain_demo.py", extra=["--objective", "map50", "--trials", "0.001,0.01"])
    check_demo(report, "yolo_ab_simulated", "yolo_ab_compare_demo.py", extra=["--epochs", "4"])
    check_demo(report, "llamafactory_simulated", "llamafactory_wetrain_demo.py")
    check_demo(report, "unsloth_simulated", "unsloth_wetrain_demo.py")
    check_demo(report, "ms_swift_simulated", "ms_swift_wetrain_demo.py", extra=["--ab"])
    check_demo(report, "pytrio_simulated", "pytrio_wetrain_demo.py", with_root=False)
    check_demo(report, "pytrio_autotrain_simulated", "pytrio_autotrain_demo.py")

    if has_mod("jax") and has_mod("optax"):
        check_demo(report, "jax_optax_real", "optax_wetrain_demo.py")
        check_pytest(report, "integration_optax", ["tests/integration/test_optax_training.py"])
    else:
        report.add(CheckResult(name="jax_optax_real", kind="demo", status="skipped", detail="jax/optax missing"))
        report.add(CheckResult(name="integration_optax", kind="pytest", status="skipped", detail="jax/optax missing"))

    hf_missing = hf_trainer_missing()
    if not hf_missing:
        check_demo(
            report,
            "hf_trainer_offline",
            "hf_trainer_wetrain_demo.py",
            extra=["--ab", "--max-steps", "8"],
        )
    else:
        report.add(
            CheckResult(
                name="hf_trainer_offline",
                kind="demo",
                status="skipped",
                detail=f"{'/'.join(hf_missing)} missing",
            )
        )

    if has_mod("keras"):
        check_pytest(report, "keras_real_control", ["tests/integration/test_keras_control_e2e.py"])
    else:
        report.add(CheckResult(name="keras_real_control", kind="pytest", status="skipped", detail="keras missing"))

    trl_missing = sorted(set(missing_mods("trl", "datasets") + hf_missing))
    for framework, missing in (
        ("pytorch", missing_mods("torch")),
        ("hf", hf_missing),
        ("trl", trl_missing),
        ("lightning", [] if has_mod("lightning") else missing_mods("pytorch_lightning")),
    ):
        name = f"quickstart_{framework}"
        if missing:
            report.add(CheckResult(name=name, kind="pytest", status="skipped", detail=f"{'/'.join(missing)} missing"))
        else:
            check_pytest(report, name, [f"tests/integration/test_{name}.py", f"tests/integration/test_protect_{framework}.py"])

    if not trl_missing:
        check_demo(
            report,
            "trl_sft_offline",
            "trl_sft_wetrain_demo.py",
            extra=["--ab", "--max-steps", "8"],
        )
    else:
        report.add(
            CheckResult(
                name="trl_sft_offline",
                kind="demo",
                status="skipped",
                detail=f"{'/'.join(trl_missing)} missing",
            )
        )

    if has_mod("unsloth"):
        check_demo(report, "unsloth_real_probe", "unsloth_wetrain_demo.py", extra=["--real"])
    else:
        report.add(CheckResult(name="unsloth_real_probe", kind="demo", status="skipped", detail="unsloth missing"))

    # Optional real framework probes use local generated data and random-init weights.
    if has_mod("ultralytics") and has_mod("torch"):
        check_pytest(
            report,
            "real_yolo_accelerator_control",
            ["tests/integration/test_foreign_framework_e2e.py", "-k", "real_ultralytics"],
        )
    else:
        missing = "ultralytics missing" if not has_mod("ultralytics") else "PyTorch missing"
        report.add(CheckResult(name="real_yolo_accelerator_control", kind="pytest", status="skipped", detail=missing))

    if has_mod("swift") and has_mod("transformers"):
        check_demo(report, "ms_swift_register", "ms_swift_wetrain_demo.py", extra=["--register", "--ab"])
    else:
        report.add(
            CheckResult(
                name="ms_swift_register",
                kind="demo",
                status="skipped",
                detail="ms-swift missing" if not has_mod("swift") else "transformers missing",
            )
        )
    ms_swift_missing = sorted(set(missing_mods("swift") + hf_missing))
    if not ms_swift_missing:
        check_demo(
            report,
            "ms_swift_trainer_real",
            "ms_swift_wetrain_demo.py",
            extra=["--trainer-real", "--ab", "--max-steps", "8"],
        )
    else:
        report.add(
            CheckResult(
                name="ms_swift_trainer_real",
                kind="demo",
                status="skipped",
                detail=f"{'/'.join(ms_swift_missing)} missing",
            )
        )

    if has_mod("deepspeed"):
        check_demo(
            report,
            "deepspeed_cpu_smoke",
            "deepspeed_wetrain_demo.py",
            extra=["--ab", "--managed", "--steps", "4"],
        )
    else:
        report.add(
            CheckResult(
                name="deepspeed_cpu_smoke",
                kind="demo",
                status="skipped",
                detail="deepspeed missing",
            )
        )

    if not has_mod("unsloth"):
        report.add(CheckResult(name="unsloth_real", kind="demo", status="skipped", detail="unsloth missing (sim path covered)"))
    else:
        # Real GPU Unsloth SFT is not automated on CPU/macOS; verify import + callback attach.
        code = """
from wetrain import Experiment, InterventionPolicy
from wetrain.integrations import attach_unsloth_callback, build_unsloth_callback
import unsloth  # noqa: F401
from pathlib import Path
import tempfile
root = Path(tempfile.mkdtemp())
exp = (
    Experiment("unsloth-import")
    .artifacts(str(root))
    .optimizer("adamw", learning_rate=1e-4)
    .goal(primary_metric="loss", direction="min", max_steps=2)
    .interventions(InterventionPolicy.learning_rate(max_calls=1, cooldown_steps=1))
)
cb = build_unsloth_callback(exp.bridge())
class T:
    def __init__(self):
        self.callbacks = []
    def add_callback(self, c):
        self.callbacks.append(c)
t = T()
attach_unsloth_callback(t, cb)
assert len(t.callbacks) == 1
print("unsloth_import_ok", getattr(unsloth, "__version__", "?"))
"""
        rc, out, elapsed = run_cmd([PYTHON, "-c", code], timeout=120)
        if rc == 0 and "unsloth_import_ok" in out:
            ver = next((line for line in out.splitlines() if "unsloth_import_ok" in line), "").strip()
            report.add(
                CheckResult(
                    name="unsloth_import_attach",
                    kind="demo",
                    status="passed",
                    detail=f"{ver}; full GPU SFT not automated on this host",
                    seconds=elapsed,
                )
            )
        else:
            report.add(
                CheckResult(
                    name="unsloth_import_attach",
                    kind="demo",
                    status="failed",
                    detail=out[-500:],
                    seconds=elapsed,
                )
            )

    # Tests
    foreign_unit_paths = [
        "tests/unit/test_foreign_adapters.py",
        "tests/unit/test_backend_capabilities.py",
        "tests/unit/test_optax_adapter.py",
        "tests/unit/test_foreign_control_protocol.py",
        "tests/unit/test_control_binding_builder_passthrough.py",
        "tests/unit/test_unsloth_ms_swift_adapters.py",
        "tests/unit/test_hf_trainer_control_plane.py",
        "tests/unit/test_trl_sft_control_plane.py",
    ]
    if has_mod("torch"):
        foreign_unit_paths.append("tests/unit/test_foreign_audit_regressions.py")
    else:
        report.add(
            CheckResult(
                name="unit_foreign_torch_audit",
                kind="pytest",
                status="skipped",
                detail="PyTorch missing",
            )
        )
    check_pytest(report, "unit_foreign_adapters", foreign_unit_paths)
    check_pytest(
        report,
        "integration_foreign_e2e",
        ["tests/integration/test_foreign_framework_e2e.py", "-k", "not real_ultralytics",
         "tests/integration/test_hf_trainer_distributed_control.py",
         "tests/integration/test_foreign_batch_sync.py",
         "tests/integration/test_foreign_native_control_binding.py",
         "tests/integration/test_foreign_native_action_binding.py",
         "tests/integration/test_framework_neutral_training.py",
         "tests/integration/test_adaptive_lr_real_training.py"],
        # These seven modules spawn fresh two-rank workers for each distributed
        # case. Keep their own per-case deadlines, allow for repeated imports.
        timeout=1200,
    )
    if has_mod("pytorch_lightning"):
        check_pytest(
            report,
            "integration_pytorch_lightning",
            ["tests/integration/test_lightning_control_e2e.py"],
        )
    else:
        report.add(
            CheckResult(
                name="integration_pytorch_lightning",
                kind="pytest",
                status="skipped",
                detail="pytorch-lightning missing",
            )
        )
    if has_mod("torch"):
        check_pytest(
            report,
            "integration_task_family_control",
            ["tests/integration/test_task_family_control_matrix.py"],
        )
    else:
        report.add(
            CheckResult(
                name="integration_task_family_control",
                kind="pytest",
                status="skipped",
                detail="PyTorch missing",
            )
        )
    if has_mod("deepspeed"):
        check_pytest(
            report,
            "integration_deepspeed",
            ["tests/integration/test_deepspeed_endtoend.py"],
        )
    else:
        report.add(
            CheckResult(
                name="integration_deepspeed",
                kind="pytest",
                status="skipped",
                detail="deepspeed missing",
            )
        )

    print()
    passed = sum(1 for r in report.results if r.status == "passed")
    failed = sum(1 for r in report.results if r.status == "failed")
    skipped = sum(1 for r in report.results if r.status == "skipped")
    print(f"SUMMARY  passed={passed}  failed={failed}  skipped={skipped}  total={len(report.results)}")

    if failed:
        print("\nFailed details:")
        for r in report.results:
            if r.status == "failed":
                print(f"- {r.name}: {r.detail}")
        return 1

    if skipped:
        print("\nVerdict: covered training endpoints are usable.")
        print("Skipped items need optional packages or hardware for full verification.")
    else:
        print("\nVerdict: all probed training endpoints passed in this environment.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
