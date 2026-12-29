"""Explicit JSON codecs for custom map-style PyTorch datasets in specs."""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterable, Sized
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, cast

from torch.utils.data import Dataset, IterableDataset

from ..ops.specs import TorchDatasetSpec, _validate_json_value


@dataclass(frozen=True, slots=True)
class TorchDatasetCodec:
    """Trusted builder contract for one exact map-style Dataset type."""

    codec_id: str
    dataset_type: type[Dataset[Any]]
    encode_config: Callable[[Dataset[Any]], dict[str, Any]]
    build: Callable[[dict[str, Any]], Dataset[Any]]


class TorchDatasetCodecRegistry:
    """Registry for custom datasets reconstructed from Torch execution specs.

    Specs contain only a stable codec ID, JSON-native dataset configuration,
    and the expected number of samples. They do not inline dataset contents or
    import Python classes from JSON. Use the configuration to identify an
    external, versioned data source and keep the map-style Dataset lazy when
    possible.
    """

    def __init__(self) -> None:
        self._codecs_by_id: dict[str, TorchDatasetCodec] = {}
        self._codec_ids_by_type: dict[type[Dataset[Any]], str] = {}

    def register(
        self,
        codec_id: str,
        dataset_type: type[Dataset[Any]],
        *,
        encode_config: Callable[[Dataset[Any]], dict[str, Any]],
        build: Callable[[dict[str, Any]], Dataset[Any]],
    ) -> "TorchDatasetCodecRegistry":
        """Register the config encoder and constructor for an exact dataset type."""
        if not isinstance(codec_id, str) or not codec_id.strip() or codec_id != codec_id.strip():
            raise ValueError("Torch dataset codec_id must be a non-empty, whitespace-trimmed string")
        if not isinstance(dataset_type, type) or not issubclass(dataset_type, Dataset):
            raise TypeError("Torch dataset codec dataset_type must be a map-style torch.utils.data.Dataset subclass")
        if issubclass(dataset_type, IterableDataset):
            raise TypeError("Torch dataset codecs do not support IterableDataset; use a foreign training bridge")
        if not callable(encode_config) or not callable(build):
            raise TypeError("Torch dataset codec encode_config and build must be callable")
        if codec_id in self._codecs_by_id:
            raise ValueError(f"Torch dataset codec id {codec_id!r} is already registered")
        if dataset_type in self._codec_ids_by_type:
            existing = self._codec_ids_by_type[dataset_type]
            raise ValueError(
                f"Torch dataset type {qualified_dataset_type(dataset_type)} is already registered as codec {existing!r}"
            )
        codec = TorchDatasetCodec(codec_id, dataset_type, encode_config, build)
        self._codecs_by_id[codec_id] = codec
        self._codec_ids_by_type[dataset_type] = codec_id
        return self

    @property
    def codec_ids(self) -> frozenset[str]:
        return frozenset(self._codecs_by_id)

    def codec_for_dataset(self, dataset: Dataset[Any]) -> TorchDatasetCodec | None:
        codec_id = self._codec_ids_by_type.get(type(dataset))
        return self._codecs_by_id.get(codec_id) if codec_id is not None else None

    def get(self, codec_id: str) -> TorchDatasetCodec:
        try:
            return self._codecs_by_id[codec_id]
        except KeyError as exc:
            raise ValueError(f"No custom Torch dataset codec registered for codec_id {codec_id!r}") from exc

    def worker_subset(self, codec_ids: Iterable[str]) -> "TorchDatasetCodecRegistry":
        """Return only codecs used by the spec and verify spawn serialization."""
        worker_registry = TorchDatasetCodecRegistry()
        for codec_id in sorted(set(codec_ids)):
            codec = self.get(codec_id)
            worker_registry._codecs_by_id[codec_id] = codec
            worker_registry._codec_ids_by_type[codec.dataset_type] = codec_id
        try:
            pickle.dumps(worker_registry)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(
                "Custom Torch dataset codecs used by distributed specs must be spawn-picklable; "
                "define the Dataset class and codec functions at module scope."
            ) from exc
        return worker_registry


def dataset_codec_config(codec: TorchDatasetCodec, dataset: Dataset[Any]) -> dict[str, Any]:
    """Encode and validate the stable, JSON-native config for a dataset."""
    try:
        config = codec.encode_config(dataset)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Torch dataset codec {codec.codec_id!r} failed to encode configuration: {exc}") from exc
    if not isinstance(config, dict):
        raise TypeError(f"Torch dataset codec {codec.codec_id!r} must encode configuration as a mapping")
    _validate_json_value(config, f"TorchDatasetSpec[{codec.codec_id}].codec_config")
    return deepcopy(config)


def dataset_length(dataset: Dataset[Any]) -> int:
    """Require a non-empty, finite map-style dataset for managed execution specs."""
    if isinstance(dataset, IterableDataset):
        raise TypeError("Torch execution specs require map-style datasets; IterableDataset is not supported")
    try:
        size = len(cast(Sized, dataset))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Torch execution specs require a dataset with a finite length") from exc
    if not isinstance(size, int) or size < 1:
        raise ValueError("Torch execution specs require a dataset with at least one sample")
    return size


def required_dataset_codec_ids(spec: TorchDatasetSpec) -> set[str]:
    return {spec.codec_id} if spec.codec_id is not None else set()


def validate_dataset_spec_codec(
    spec: TorchDatasetSpec,
    *,
    dataset_codecs: TorchDatasetCodecRegistry | None,
    builtin_types: set[str],
) -> None:
    """Check custom dataset codec presence and exact type identity before spawn."""
    if spec.codec_id is None:
        if spec.dataset_type not in builtin_types:
            raise ValueError(
                f"Distributed Torch specs require a registered dataset codec for custom dataset "
                f"{spec.dataset_type!r}; process-local dataset builders are not sent to workers."
            )
        return
    if dataset_codecs is None:
        raise ValueError(
            f"Torch execution spec requires custom dataset codec {spec.codec_id!r}; "
            "pass dataset_codecs explicitly to the runner."
        )
    codec = dataset_codecs.get(spec.codec_id)
    if spec.dataset_type != qualified_dataset_type(codec.dataset_type):
        raise ValueError(
            f"Torch dataset codec {codec.codec_id!r} is registered for "
            f"{qualified_dataset_type(codec.dataset_type)}, not {spec.dataset_type!r}"
        )


def qualified_dataset_type(dataset_type: type[Dataset[Any]]) -> str:
    return f"{dataset_type.__module__}.{dataset_type.__qualname__}"
