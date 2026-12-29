"""Explicit codecs for custom schedulers in portable Torch execution specs."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from ..ops.specs import TorchSchedulerSpec, _validate_json_value


@dataclass(frozen=True, slots=True)
class TorchSchedulerCodec:
    """Trusted config encoder and builder for one exact scheduler type."""

    codec_id: str
    scheduler_type: type[LRScheduler]
    encode_config: Callable[[LRScheduler], dict[str, Any]]
    build: Callable[[Optimizer, dict[str, Any]], LRScheduler]


class TorchSchedulerCodecRegistry:
    """Registry for custom schedulers reconstructed from JSON execution specs.

    Scheduler classes and builders are trusted caller code. Specs carry the
    stable codec ID, JSON constructor configuration and scheduler state; the
    restored scheduler is always built against the restored optimizer.
    """

    def __init__(self) -> None:
        self._codecs_by_id: dict[str, TorchSchedulerCodec] = {}
        self._codec_ids_by_type: dict[type[LRScheduler], str] = {}

    def register(
        self,
        codec_id: str,
        scheduler_type: type[LRScheduler],
        *,
        encode_config: Callable[[LRScheduler], dict[str, Any]],
        build: Callable[[Optimizer, dict[str, Any]], LRScheduler],
    ) -> "TorchSchedulerCodecRegistry":
        """Register config serialization and construction for an exact type."""
        if not isinstance(codec_id, str) or not codec_id.strip() or codec_id != codec_id.strip():
            raise ValueError("Torch scheduler codec_id must be a non-empty, whitespace-trimmed string")
        if not isinstance(scheduler_type, type) or not issubclass(scheduler_type, LRScheduler):
            raise TypeError("Torch scheduler codec scheduler_type must be a torch LRScheduler subclass")
        if not callable(encode_config) or not callable(build):
            raise TypeError("Torch scheduler codec encode_config and build must be callable")
        if codec_id in self._codecs_by_id:
            raise ValueError(f"Torch scheduler codec id {codec_id!r} is already registered")
        if scheduler_type in self._codec_ids_by_type:
            existing = self._codec_ids_by_type[scheduler_type]
            raise ValueError(
                f"Torch scheduler type {qualified_scheduler_type(scheduler_type)} is already registered "
                f"as codec {existing!r}"
            )
        codec = TorchSchedulerCodec(codec_id, scheduler_type, encode_config, build)
        self._codecs_by_id[codec_id] = codec
        self._codec_ids_by_type[scheduler_type] = codec_id
        return self

    @property
    def codec_ids(self) -> frozenset[str]:
        return frozenset(self._codecs_by_id)

    def codec_for_scheduler(self, scheduler: LRScheduler) -> TorchSchedulerCodec | None:
        codec_id = self._codec_ids_by_type.get(type(scheduler))
        return self._codecs_by_id.get(codec_id) if codec_id is not None else None

    def get(self, codec_id: str) -> TorchSchedulerCodec:
        try:
            return self._codecs_by_id[codec_id]
        except KeyError as exc:
            raise ValueError(f"No custom Torch scheduler codec registered for codec_id {codec_id!r}") from exc

    def worker_subset(self, codec_ids: Iterable[str]) -> "TorchSchedulerCodecRegistry":
        """Return only referenced codecs and verify their spawn serialization."""
        worker_registry = TorchSchedulerCodecRegistry()
        for codec_id in sorted(set(codec_ids)):
            codec = self.get(codec_id)
            worker_registry._codecs_by_id[codec_id] = codec
            worker_registry._codec_ids_by_type[codec.scheduler_type] = codec_id
        try:
            pickle.dumps(worker_registry)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "Custom Torch scheduler codecs used by distributed specs must be spawn-picklable; "
                "define the scheduler class and codec functions at module scope."
            ) from exc
        return worker_registry


def scheduler_codec_config(codec: TorchSchedulerCodec, scheduler: LRScheduler) -> dict[str, Any]:
    """Encode and validate the JSON-native constructor config for a scheduler."""
    try:
        config = codec.encode_config(scheduler)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Torch scheduler codec {codec.codec_id!r} failed to encode configuration: {exc}") from exc
    if not isinstance(config, dict):
        raise TypeError(f"Torch scheduler codec {codec.codec_id!r} must encode configuration as a mapping")
    _validate_json_value(config, f"TorchSchedulerSpec[{codec.codec_id}].codec_config")
    return deepcopy(config)


def required_scheduler_codec_ids(spec: TorchSchedulerSpec | None) -> set[str]:
    if spec is None or spec.codec_id is None:
        return set()
    return {spec.codec_id}


def validate_scheduler_spec_codec(
    spec: TorchSchedulerSpec | None,
    *,
    scheduler_codecs: TorchSchedulerCodecRegistry | None,
    builtin_types: set[str],
) -> None:
    """Validate codec presence and exact scheduler identity before spawning."""
    if spec is None:
        return
    if spec.codec_id is None:
        if spec.scheduler_type not in builtin_types:
            raise ValueError(
                "Distributed Torch specs require a registered scheduler codec for custom scheduler "
                f"{spec.scheduler_type!r}; process-local scheduler builders are not sent to workers."
            )
        return
    if scheduler_codecs is None:
        raise ValueError(
            f"Torch execution spec requires custom scheduler codec {spec.codec_id!r}; "
            "pass scheduler_codecs explicitly to the runner."
        )
    codec = scheduler_codecs.get(spec.codec_id)
    if spec.scheduler_type != qualified_scheduler_type(codec.scheduler_type):
        raise ValueError(
            f"Torch scheduler codec {codec.codec_id!r} is registered for "
            f"{qualified_scheduler_type(codec.scheduler_type)}, not {spec.scheduler_type!r}"
        )


def qualified_scheduler_type(scheduler_type: type[LRScheduler]) -> str:
    return f"{scheduler_type.__module__}.{scheduler_type.__qualname__}"
