"""Explicit JSON codecs for custom PyTorch loss modules in execution specs."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from torch import nn

from ..ops.specs import TorchLossSpec, _validate_json_value


@dataclass(frozen=True, slots=True)
class TorchLossCodec:
    """Trusted builder contract for one exact custom ``nn.Module`` loss type."""

    codec_id: str
    loss_type: type[nn.Module]
    encode_config: Callable[[nn.Module], dict[str, Any]]
    build: Callable[[dict[str, Any]], nn.Module]


class TorchLossCodecRegistry:
    """Registry for custom losses reconstructed from Torch execution specs.

    Specs contain a stable codec identifier and JSON-native constructor
    configuration. Trusted Python code is supplied out of band and never
    imported from a spec. Module buffers and frozen parameters are carried in
    the loss ``state_dict``.
    """

    def __init__(self) -> None:
        self._codecs_by_id: dict[str, TorchLossCodec] = {}
        self._codec_ids_by_type: dict[type[nn.Module], str] = {}

    def register(
        self,
        codec_id: str,
        loss_type: type[nn.Module],
        *,
        encode_config: Callable[[nn.Module], dict[str, Any]],
        build: Callable[[dict[str, Any]], nn.Module],
    ) -> "TorchLossCodecRegistry":
        """Register the encoder and constructor for an exact loss module type."""
        if not isinstance(codec_id, str) or not codec_id.strip() or codec_id != codec_id.strip():
            raise ValueError("Torch loss codec_id must be a non-empty, whitespace-trimmed string")
        if not isinstance(loss_type, type) or not issubclass(loss_type, nn.Module):
            raise TypeError("Torch loss codec loss_type must be an nn.Module subclass")
        if not callable(encode_config) or not callable(build):
            raise TypeError("Torch loss codec encode_config and build must be callable")
        if codec_id in self._codecs_by_id:
            raise ValueError(f"Torch loss codec id {codec_id!r} is already registered")
        if loss_type in self._codec_ids_by_type:
            existing = self._codec_ids_by_type[loss_type]
            raise ValueError(
                f"Torch loss type {qualified_loss_type(loss_type)} is already registered as codec {existing!r}"
            )
        codec = TorchLossCodec(codec_id, loss_type, encode_config, build)
        self._codecs_by_id[codec_id] = codec
        self._codec_ids_by_type[loss_type] = codec_id
        return self

    @property
    def codec_ids(self) -> frozenset[str]:
        return frozenset(self._codecs_by_id)

    def codec_for_loss(self, loss_fn: nn.Module) -> TorchLossCodec | None:
        codec_id = self._codec_ids_by_type.get(type(loss_fn))
        return self._codecs_by_id.get(codec_id) if codec_id is not None else None

    def get(self, codec_id: str) -> TorchLossCodec:
        try:
            return self._codecs_by_id[codec_id]
        except KeyError as exc:
            raise ValueError(f"No custom Torch loss codec registered for codec_id {codec_id!r}") from exc

    def worker_subset(self, codec_ids: Iterable[str]) -> "TorchLossCodecRegistry":
        """Return only codecs used by the spec and verify spawn serialization."""
        worker_registry = TorchLossCodecRegistry()
        for codec_id in sorted(set(codec_ids)):
            codec = self.get(codec_id)
            worker_registry._codecs_by_id[codec_id] = codec
            worker_registry._codec_ids_by_type[codec.loss_type] = codec_id
        try:
            pickle.dumps(worker_registry)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "Custom Torch loss codecs used by distributed specs must be spawn-picklable; "
                "define the loss class and codec functions at module scope."
            ) from exc
        return worker_registry


def loss_codec_config(codec: TorchLossCodec, loss_fn: nn.Module) -> dict[str, Any]:
    """Encode and validate stable constructor configuration for a loss."""
    try:
        config = codec.encode_config(loss_fn)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Torch loss codec {codec.codec_id!r} failed to encode configuration: {exc}") from exc
    if not isinstance(config, dict):
        raise TypeError(f"Torch loss codec {codec.codec_id!r} must encode configuration as a mapping")
    _validate_json_value(config, f"TorchLossSpec[{codec.codec_id}].init_kwargs")
    return deepcopy(config)


def required_loss_codec_ids(spec: TorchLossSpec) -> set[str]:
    """Return the optional registered codec required by a loss spec."""
    return {spec.codec_id} if spec.codec_id is not None else set()


def validate_loss_spec_codec(
    spec: TorchLossSpec,
    *,
    loss_codecs: TorchLossCodecRegistry | None,
    builtin_types: set[str],
) -> None:
    """Check loss reconstruction and registered-codec identity before spawn."""
    if spec.codec_id is None:
        if spec.loss_type not in builtin_types:
            raise ValueError(
                f"Distributed Torch specs require a registered loss codec for custom loss "
                f"{spec.loss_type!r}; process-local loss builders are not sent to workers."
            )
        return
    if loss_codecs is None:
        raise ValueError(
            f"Torch execution spec requires custom loss codec {spec.codec_id!r}; "
            "pass loss_codecs explicitly to the runner."
        )
    codec = loss_codecs.get(spec.codec_id)
    if spec.loss_type != qualified_loss_type(codec.loss_type):
        raise ValueError(
            f"Torch loss codec {codec.codec_id!r} is registered for "
            f"{qualified_loss_type(codec.loss_type)}, not {spec.loss_type!r}"
        )


def validate_rebuilt_loss(loss_fn: nn.Module, codec: TorchLossCodec) -> None:
    """Reject loss parameters whose optimizer contract is not represented by specs."""
    if type(loss_fn) is not codec.loss_type:
        raise TypeError(f"Torch loss codec {codec.codec_id!r} must build exactly {qualified_loss_type(codec.loss_type)}")
    if any(parameter.requires_grad for parameter in loss_fn.parameters()):
        raise ValueError(
            f"Torch loss codec {codec.codec_id!r} built a trainable loss; execution specs do not yet encode "
            "optimizer parameter ownership for loss modules. Freeze its parameters or use a loss without parameters."
        )


def qualified_loss_type(loss_type: type[nn.Module]) -> str:
    return f"{loss_type.__module__}.{loss_type.__qualname__}"
