from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..ops.specs import TorchExecutionSpec


@dataclass(slots=True)
class LaunchCommand:
    command: list[str]
    env: dict[str, str] = field(default_factory=dict)
    spec_path: Path | None = None
    config_path: Path | None = None


@dataclass(slots=True)
class TorchrunLaunchConfig:
    nproc_per_node: int = 1
    nnodes: int = 1
    node_rank: int | None = None
    master_addr: str | None = None
    master_port: int | None = None
    module: bool = False
    extra_args: list[str] = field(default_factory=list)


@dataclass(slots=True)
class DeepSpeedLaunchConfig:
    num_gpus: int | None = None
    num_nodes: int | None = None
    hostfile: str | None = None
    deepspeed_config: dict[str, Any] = field(default_factory=dict)
    extra_args: list[str] = field(default_factory=list)


def torchrun_command(
    script: str | Path,
    *,
    spec: TorchExecutionSpec | None = None,
    output_dir: str | Path = "artifacts/launch",
    config: TorchrunLaunchConfig | None = None,
    script_args: list[str] | None = None,
) -> LaunchCommand:
    active = config or TorchrunLaunchConfig()
    output_path = Path(output_dir)
    spec_path = _write_spec(spec, output_path) if spec is not None else None
    command = [
        "torchrun",
        f"--nproc_per_node={active.nproc_per_node}",
        f"--nnodes={active.nnodes}",
    ]
    if active.node_rank is not None:
        command.append(f"--node_rank={active.node_rank}")
    if active.master_addr is not None:
        command.append(f"--master_addr={active.master_addr}")
    if active.master_port is not None:
        command.append(f"--master_port={active.master_port}")
    command.extend(active.extra_args)
    if active.module:
        command.append("-m")
    command.append(str(script))
    if spec_path is not None:
        command.extend(["--wetrain-spec", str(spec_path)])
    command.extend(script_args or [])
    return LaunchCommand(command=command, spec_path=spec_path)


def deepspeed_command(
    script: str | Path,
    *,
    spec: TorchExecutionSpec | None = None,
    output_dir: str | Path = "artifacts/launch",
    config: DeepSpeedLaunchConfig | None = None,
    script_args: list[str] | None = None,
) -> LaunchCommand:
    active = config or DeepSpeedLaunchConfig()
    output_path = Path(output_dir)
    spec_path = _write_spec(spec, output_path) if spec is not None else None
    config_path = _write_deepspeed_config(active.deepspeed_config, output_path) if active.deepspeed_config else None
    command = ["deepspeed"]
    if active.num_gpus is not None:
        command.append(f"--num_gpus={active.num_gpus}")
    if active.num_nodes is not None:
        command.append(f"--num_nodes={active.num_nodes}")
    if active.hostfile is not None:
        command.extend(["--hostfile", active.hostfile])
    command.extend(active.extra_args)
    command.append(str(script))
    if spec_path is not None:
        command.extend(["--wetrain-spec", str(spec_path)])
    if config_path is not None:
        command.extend(["--deepspeed", "--deepspeed_config", str(config_path)])
    command.extend(script_args or [])
    return LaunchCommand(command=command, spec_path=spec_path, config_path=config_path)


def _write_spec(spec: TorchExecutionSpec, output_dir: Path) -> Path:
    return spec.to_json(output_dir / f"{spec.experiment_name}-execution-spec.json")


def _write_deepspeed_config(config: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "deepspeed_config.json"
    path.write_text(json.dumps(config, indent=2, sort_keys=True), encoding="utf-8")
    return path
