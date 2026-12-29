"""Explicit JSON codecs for custom PyTorch model modules in execution specs."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from torch import nn

from ..ops.specs import TorchModelSpec, _validate_json_value


@dataclass(frozen=True, slots=True)
class TorchModelCodec:
    """Trusted builder contract for one exact custom ``nn.Module`` type."""

    codec_id: str
    model_type: type[nn.Module]
    encode_config: Callable[[nn.Module], dict[str, Any]]
    build: Callable[[dict[str, Any]], nn.Module]


class TorchModelCodecRegistry:
    """Explicit registry for custom models reconstructed from Torch specs.

    Specs contain only a stable ``codec_id`` and JSON-native constructor
    configuration. Model classes and factories are supplied by trusted caller
    code and are never imported from a spec.
    """

    def __init__(self) -> None:
        self._codecs_by_id: dict[str, TorchModelCodec] = {}
        self._codec_ids_by_type: dict[type[nn.Module], str] = {}

    def register(
        self,
        codec_id: str,
        model_type: type[nn.Module],
        *,
        encode_config: Callable[[nn.Module], dict[str, Any]],
        build: Callable[[dict[str, Any]], nn.Module],
    ) -> "TorchModelCodecRegistry":
        """Register the encoder and constructor for an exact module type."""
        if not isinstance(codec_id, str) or not codec_id.strip() or codec_id != codec_id.strip():
            raise ValueError("Torch model codec_id must be a non-empty, whitespace-trimmed string")
        if not isinstance(model_type, type) or not issubclass(model_type, nn.Module):
            raise TypeError("Torch model codec model_type must be an nn.Module subclass")
        if not callable(encode_config) or not callable(build):
            raise TypeError("Torch model codec encode_config and build must be callable")
        if codec_id in self._codecs_by_id:
            raise ValueError(f"Torch model codec id {codec_id!r} is already registered")
        if model_type in self._codec_ids_by_type:
            existing = self._codec_ids_by_type[model_type]
            raise ValueError(
                f"Torch model type {model_type.__module__}.{model_type.__qualname__} "
                f"is already registered as codec {existing!r}"
            )
        codec = TorchModelCodec(codec_id, model_type, encode_config, build)
        self._codecs_by_id[codec_id] = codec
        self._codec_ids_by_type[model_type] = codec_id
        return self

    @property
    def codec_ids(self) -> frozenset[str]:
        return frozenset(self._codecs_by_id)

    def codec_for_model(self, model: nn.Module) -> TorchModelCodec | None:
        codec_id = self._codec_ids_by_type.get(type(model))
        return self._codecs_by_id.get(codec_id) if codec_id is not None else None

    def get(self, codec_id: str) -> TorchModelCodec:
        try:
            return self._codecs_by_id[codec_id]
        except KeyError as exc:
            raise ValueError(f"No custom Torch model codec registered for codec_id {codec_id!r}") from exc

    def worker_subset(self, codec_ids: Iterable[str]) -> "TorchModelCodecRegistry":
        """Return only codecs used by the spec and verify spawn serialization."""
        worker_registry = TorchModelCodecRegistry()
        for codec_id in sorted(set(codec_ids)):
            codec = self.get(codec_id)
            worker_registry._codecs_by_id[codec_id] = codec
            worker_registry._codec_ids_by_type[codec.model_type] = codec_id
        try:
            pickle.dumps(worker_registry)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "Custom Torch model codecs used by distributed specs must be spawn-picklable; "
                "define the model class and codec functions at module scope."
            ) from exc
        return worker_registry


def model_codec_config(codec: TorchModelCodec, model: nn.Module) -> dict[str, Any]:
    """Encode and validate stable constructor configuration for a model."""
    try:
        config = codec.encode_config(model)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Torch model codec {codec.codec_id!r} failed to encode configuration: {exc}") from exc
    if not isinstance(config, dict):
        raise TypeError(f"Torch model codec {codec.codec_id!r} must encode configuration as a mapping")
    _validate_json_value(config, f"TorchModelSpec[{codec.codec_id}].init_kwargs")
    return deepcopy(config)


def required_model_codec_ids(spec: TorchModelSpec) -> set[str]:
    """Collect model codec identifiers from a nested module spec."""
    result: set[str] = set()

    def visit(item: TorchModelSpec) -> None:
        if item.codec_id is not None:
            result.add(item.codec_id)
        for child in item.children:
            visit(child)

    visit(TorchModelSpec.from_dict(spec))
    return result


def validate_model_spec_codecs(
    spec: TorchModelSpec,
    *,
    model_codecs: TorchModelCodecRegistry | None,
    builtin_types: set[str],
) -> None:
    """Validate codec identity and reject process-local builders before spawn."""
    spec = TorchModelSpec.from_dict(spec)
    if spec.codec_id is not None:
        if spec.children:
            raise ValueError("Custom Torch model codec specs must own the complete module tree")
        if model_codecs is None:
            raise ValueError(
                f"Torch execution spec requires custom model codec {spec.codec_id!r}; "
                "pass model_codecs explicitly to the runner."
            )
        codec = model_codecs.get(spec.codec_id)
        if spec.module_type != qualified_model_type(codec.model_type):
            raise ValueError(
                f"Torch model codec {codec.codec_id!r} is registered for "
                f"{qualified_model_type(codec.model_type)}, not {spec.module_type!r}"
            )
    elif spec.module_type not in builtin_types:
        raise ValueError(
            f"Distributed Torch specs require a registered model codec for custom module "
            f"{spec.module_type!r}; process-local register_module_builder entries are not sent to workers."
        )
    for child in spec.children:
        validate_model_spec_codecs(child, model_codecs=model_codecs, builtin_types=builtin_types)


def qualified_model_type(model_type: type[nn.Module]) -> str:
    return f"{model_type.__module__}.{model_type.__qualname__}"
