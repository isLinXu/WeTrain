"""Resource-limited local Python code executor for ReTool rollouts.

Security boundary (per ``SwanHubX/pytrio-skill`` ReTool guidance):
- Runs model-generated code in an isolated child subprocess with:
  * Stripped environment variables (removes ``PYTRIO_API_KEY``, ``SWANLAB_API_KEY``,
    cloud/SSH credentials, and parent secrets; passes only minimal locale/PATH).
  * Ephemeral per-call temporary working directory.
  * Wall-clock timeout, CPU time rlimit, and stdout/stderr truncation.
- NOTE: A local subprocess controls accidental resource consumption and prevents
  credential leakage via env vars, but does NOT provide OS-level kernel/network
  sandboxing against adversarial code. For untrusted models in production, run
  inside an ephemeral container or microVM.
"""

from __future__ import annotations

import asyncio
import os
import resource
import sys
import tempfile
import time
from dataclasses import dataclass


@dataclass(slots=True)
class SandboxResult:
    status: str  # "ok" | "error" | "timeout"
    stdout: str
    stderr: str
    returncode: int | None
    latency_seconds: float


def _apply_child_limits(cpu_seconds: int) -> None:
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    except (ValueError, OSError):
        pass


def _minimal_env() -> dict[str, str]:
    """Build a sanitized environment with zero API keys or user credentials."""
    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    return env


async def execute_python_async(
    code: str,
    *,
    timeout_seconds: float = 5.0,
    max_output_chars: int = 2048,
    python_executable: str | None = None,
) -> SandboxResult:
    """Execute ``code`` in a sanitized child Python process with wall-clock timeout."""
    exe = python_executable or sys.executable
    cpu_limit = max(1, int(timeout_seconds) + 1)
    t0 = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="wetrain-retool-exec-") as tmp_dir:
        proc = await asyncio.create_subprocess_exec(
            exe,
            "-I",  # isolated mode: ignores user site & PYTHON* env vars
            "-c",
            code,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=tmp_dir,
            env=_minimal_env(),
            preexec_fn=lambda: _apply_child_limits(cpu_limit),
        )
        try:
            raw_out, raw_err = await asyncio.wait_for(proc.communicate(), timeout=timeout_seconds)
            elapsed = time.perf_counter() - t0
            stdout = raw_out.decode("utf-8", errors="replace")[:max_output_chars]
            stderr = raw_err.decode("utf-8", errors="replace")[:max_output_chars]
            status = "ok" if proc.returncode == 0 else "error"
            return SandboxResult(
                status=status,
                stdout=stdout,
                stderr=stderr,
                returncode=proc.returncode,
                latency_seconds=elapsed,
            )
        except asyncio.TimeoutError:
            try:
                proc.kill()
                await proc.wait()
            except ProcessLookupError:
                pass
            elapsed = time.perf_counter() - t0
            return SandboxResult(
                status="timeout",
                stdout="",
                stderr=f"Execution timed out after {timeout_seconds:.1f}s",
                returncode=None,
                latency_seconds=elapsed,
            )
