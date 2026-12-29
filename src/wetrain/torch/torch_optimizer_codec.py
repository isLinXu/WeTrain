"""Explicit codecs for custom optimizers in portable Torch execution specs."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from torch import nn
from torch.optim import Optimizer

from ..ops.specs import TorchOptimizerSpec, _validate_json_value


@dataclass(frozen=True, slots=True)
class TorchOptimizerCodec:
    """Trusted config encoder and builder for one exact optimizer type."""

    codec_id: str
    optimizer_type: type[Optimizer]
    encode_config: Callable[[Optimizer], dict[str, Any]]
    build: Callable[[list[list[nn.Parameter]], dict[str, Any]], Optimizer]


class TorchOptimizerCodecRegistry:
    """Registry for custom optimizers reconstructed from JSON execution specs.

    Optimizer classes and builders are trusted caller code. A spec stores the
    stable codec ID, JSON configuration, and each parameter group's ordered
    model parameter names. It never imports a class named in the JSON payload.
    """

    def __init__(self) -> None:
        self._codecs_by_id: dict[str, TorchOptimizerCodec] = {}
        self._codec_ids_by_type: dict[type[Optimizer], str] = {}

    def register(
        self,
        codec_id: str,
        optimizer_type: type[Optimizer],
        *,
        encode_config: Callable[[Optimizer], dict[str, Any]],
        build: Callable[[list[list[nn.Parameter]], dict[str, Any]], Optimizer],
    ) -> "TorchOptimizerCodecRegistry":
        """Register config serialization and construction for an exact type."""
        if not isinstance(codec_id, str) or not codec_id.strip() or codec_id != codec_id.strip():
            raise ValueError("Torch optimizer codec_id must be a non-empty, whitespace-trimmed string")
        if not isinstance(optimizer_type, type) or not issubclass(optimizer_type, Optimizer):
            raise TypeError("Torch optimizer codec optimizer_type must be a torch.optim.Optimizer subclass")
        if not callable(encode_config) or not callable(build):
            raise TypeError("Torch optimizer codec encode_config and build must be callable")
        if codec_id in self._codecs_by_id:
            raise ValueError(f"Torch optimizer codec id {codec_id!r} is already registered")
        if optimizer_type in self._codec_ids_by_type:
            existing = self._codec_ids_by_type[optimizer_type]
            raise ValueError(
                f"Torch optimizer type {qualified_optimizer_type(optimizer_type)} is already registered "
                f"as codec {existing!r}"
            )
        codec = TorchOptimizerCodec(codec_id, optimizer_type, encode_config, build)
        self._codecs_by_id[codec_id] = codec
        self._codec_ids_by_type[optimizer_type] = codec_id
        return self

    @property
    def codec_ids(self) -> frozenset[str]:
        return frozenset(self._codecs_by_id)

    def codec_for_optimizer(self, optimizer: Optimizer) -> TorchOptimizerCodec | None:
        codec_id = self._codec_ids_by_type.get(type(optimizer))
        return self._codecs_by_id.get(codec_id) if codec_id is not None else None

    def get(self, codec_id: str) -> TorchOptimizerCodec:
        try:
            return self._codecs_by_id[codec_id]
        except KeyError as exc:
            raise ValueError(f"No custom Torch optimizer codec registered for codec_id {codec_id!r}") from exc

    def worker_subset(self, codec_ids: Iterable[str]) -> "TorchOptimizerCodecRegistry":
        """Return only referenced codecs and verify their spawn serialization."""
        worker_registry = TorchOptimizerCodecRegistry()
        for codec_id in sorted(set(codec_ids)):
            codec = self.get(codec_id)
            worker_registry._codecs_by_id[codec_id] = codec
            worker_registry._codec_ids_by_type[codec.optimizer_type] = codec_id
        try:
            pickle.dumps(worker_registry)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "Custom Torch optimizer codecs used by distributed specs must be spawn-picklable; "
                "define the optimizer class and codec functions at module scope."
            ) from exc
        return worker_registry


def optimizer_codec_config(codec: TorchOptimizerCodec, optimizer: Optimizer) -> dict[str, Any]:
    """Encode and validate the JSON-native constructor config for an optimizer."""
    try:
        config = codec.encode_config(optimizer)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Torch optimizer codec {codec.codec_id!r} failed to encode configuration: {exc}") from exc
    if not isinstance(config, dict):
        raise TypeError(f"Torch optimizer codec {codec.codec_id!r} must encode configuration as a mapping")
    _validate_json_value(config, f"TorchOptimizerSpec[{codec.codec_id}].codec_config")
    return deepcopy(config)


def optimizer_parameter_groups(optimizer: Optimizer, model: nn.Module) -> list[list[str]]:
    """Map each optimizer group to stable, ordered names from its owning model."""
    names_by_identity: dict[int, str] = {}
    for name, parameter in model.named_parameters():
        names_by_identity.setdefault(id(parameter), name)

    groups: list[list[str]] = []
    seen: set[int] = set()
    for group_index, group in enumerate(optimizer.param_groups):
        names: list[str] = []
        for parameter in group["params"]:
            parameter_name = names_by_identity.get(id(parameter))
            if parameter_name is None:
                raise ValueError(
                    "Custom Torch optimizer specs require every optimized parameter to belong to the model; "
                    f"parameter group {group_index} contains an unnamed parameter."
                )
            if id(parameter) in seen:
                raise ValueError("Custom Torch optimizer specs do not support a parameter appearing in multiple groups")
            seen.add(id(parameter))
            names.append(parameter_name)
        groups.append(names)
    if not groups:
        raise ValueError("Custom Torch optimizer specs require at least one parameter group")
    return groups


def required_optimizer_codec_ids(spec: TorchOptimizerSpec) -> set[str]:
    return {spec.codec_id} if spec.codec_id is not None else set()


def validate_optimizer_spec_codec(
    spec: TorchOptimizerSpec,
    *,
    optimizer_codecs: TorchOptimizerCodecRegistry | None,
    builtin_types: set[str],
) -> None:
    """Validate codec presence and exact optimizer identity before spawning."""
    if spec.codec_id is None:
        if spec.optimizer_type not in builtin_types:
            raise ValueError(
                "Distributed Torch specs require a registered optimizer codec for custom optimizer "
                f"{spec.optimizer_type!r}; process-local optimizer builders are not sent to workers."
            )
        return
    if optimizer_codecs is None:
        raise ValueError(
            f"Torch execution spec requires custom optimizer codec {spec.codec_id!r}; "
            "pass optimizer_codecs explicitly to the runner."
        )
    codec = optimizer_codecs.get(spec.codec_id)
    if spec.optimizer_type != qualified_optimizer_type(codec.optimizer_type):
        raise ValueError(
            f"Torch optimizer codec {codec.codec_id!r} is registered for "
            f"{qualified_optimizer_type(codec.optimizer_type)}, not {spec.optimizer_type!r}"
        )


def qualified_optimizer_type(optimizer_type: type[Optimizer]) -> str:
    return f"{optimizer_type.__module__}.{optimizer_type.__qualname__}"
