"""Protocols and helpers for explicit training-data checkpoint state."""

from __future__ import annotations

import importlib
import math
import random
from collections.abc import Mapping
from copy import deepcopy
from typing import Any, Protocol


class DataStateProvider(Protocol):
    """Capture and restore the next data item for Managed Torch recovery.

    Implementations must return JSON-native state and validate that the saved
    state belongs to the configured dataset/sampler. Exact provider recovery
    uses DataLoader(num_workers=0); distributed rank-local provider state is
    supported for DDP when every rank participates in checkpoint export and
    restore with the same world size. Managed Torch can opt into worker RNG
    replay at epoch boundaries with replay_worker_rng_state=True; see the
    integration guide for its stricter loader and checkpoint requirements.
    """

    def state_dict(self) -> dict[str, Any]:
        """Return JSON-native state describing the next data item to consume."""

    def validate_state_dict(self, state: dict[str, Any]) -> None:
        """Check compatibility without mutating the provider."""

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Validate and restore a state produced by :meth:`state_dict`."""


class GeneratorStateBundle:
    """Save named Python, NumPy, and PyTorch RNG objects as JSON-native state.

    A bundle is useful inside a :class:`DataStateProvider` for generators
    owned by a map-style dataset or sampler. It captures only the generator
    objects explicitly passed to it; it cannot reach copies held by DataLoader
    workers. Optional NumPy and PyTorch imports happen only when their generator
    types are used.

    Args:
        generators: Stable names mapped to ``random.Random``,
            ``numpy.random.Generator``, or ``torch.Generator`` instances.
    """

    SCHEMA_VERSION = 1

    def __init__(self, generators: Mapping[str, Any]) -> None:
        if not isinstance(generators, Mapping):
            raise TypeError("generators must be a mapping of stable names to RNG objects")
        self.generators = dict(generators)
        for name, generator in self.generators.items():
            if not isinstance(name, str) or not name:
                raise ValueError("generator names must be non-empty strings")
            self._kind(generator)

    @staticmethod
    def _kind(generator: Any) -> str:
        if isinstance(generator, random.Random):
            return "python_random"
        generator_type = type(generator)
        module = generator_type.__module__
        name = generator_type.__name__
        if module.startswith("numpy.random") and name == "Generator":
            return "numpy_generator"
        if module.startswith("torch") and name == "Generator":
            return "torch_generator"
        raise TypeError(
            "GeneratorStateBundle supports random.Random, numpy.random.Generator, "
            "and torch.Generator instances"
        )

    def state_dict(self) -> dict[str, Any]:
        """Return the bundle in a JSON-native, versioned format."""
        saved: dict[str, Any] = {}
        for name, generator in self.generators.items():
            kind = self._kind(generator)
            if kind == "python_random":
                saved[name] = {"kind": kind, "state": _to_json_native(generator.getstate())}
            elif kind == "numpy_generator":
                bit_generator = generator.bit_generator
                saved[name] = {
                    "kind": kind,
                    "bit_generator": type(bit_generator).__name__,
                    "state": _to_json_native(bit_generator.state),
                }
            else:
                saved[name] = {
                    "kind": kind,
                    "device": str(generator.device),
                    "state": generator.get_state().tolist(),
                }
        return {"schema_version": self.SCHEMA_VERSION, "generators": saved}

    def validate_state_dict(self, state: dict[str, Any]) -> None:
        """Validate schema and generator compatibility without changing RNGs."""
        if not isinstance(state, dict) or type(state.get("schema_version")) is not int:
            raise ValueError("generator bundle state must include an integer schema_version")
        if state["schema_version"] != self.SCHEMA_VERSION:
            raise ValueError(f"unsupported generator bundle schema: {state['schema_version']!r}")
        saved_generators = state.get("generators")
        if not isinstance(saved_generators, dict) or saved_generators.keys() != self.generators.keys():
            raise ValueError("saved generator names do not match configured generators")

        for name, generator in self.generators.items():
            saved = saved_generators[name]
            if not isinstance(saved, dict):
                raise ValueError(f"saved generator state for {name!r} must be a dictionary")
            kind = self._kind(generator)
            if saved.get("kind") != kind:
                raise ValueError(f"saved generator type for {name!r} does not match")

            if kind == "python_random":
                if saved.keys() != {"kind", "state"}:
                    raise ValueError(f"saved Python RNG state for {name!r} has an invalid shape")
                python_probe = random.Random()
                try:
                    python_probe.setstate(_tuple_tree(saved["state"]))
                except (OverflowError, TypeError, ValueError) as exc:
                    raise ValueError(f"saved Python RNG state for {name!r} is invalid") from exc
            elif kind == "numpy_generator":
                bit_generator = generator.bit_generator
                if saved.keys() != {"kind", "bit_generator", "state"}:
                    raise ValueError(f"saved NumPy RNG state for {name!r} has an invalid shape")
                if saved["bit_generator"] != type(bit_generator).__name__:
                    raise ValueError(f"saved NumPy bit generator for {name!r} does not match")
                try:
                    numpy_probe = deepcopy(bit_generator)
                    numpy_probe.state = _restore_like(saved["state"], bit_generator.state)
                except (AttributeError, OverflowError, TypeError, ValueError) as exc:
                    raise ValueError(f"saved NumPy RNG state for {name!r} is invalid") from exc
            else:
                if saved.keys() != {"kind", "device", "state"}:
                    raise ValueError(f"saved Torch RNG state for {name!r} has an invalid shape")
                if saved["device"] != str(generator.device):
                    raise ValueError(f"saved Torch generator device for {name!r} does not match")
                state_bytes = _torch_state_bytes(saved["state"], name)
                torch: Any = importlib.import_module("torch")
                try:
                    torch_probe = torch.Generator(device=generator.device)
                    torch_probe.set_state(torch.tensor(state_bytes, dtype=torch.uint8))
                except (RuntimeError, TypeError, ValueError) as exc:
                    raise ValueError(f"saved Torch RNG state for {name!r} is invalid") from exc

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore all configured generators after validating the whole bundle."""
        self.validate_state_dict(state)
        saved_generators = state["generators"]
        for name, generator in self.generators.items():
            saved = saved_generators[name]
            kind = self._kind(generator)
            if kind == "python_random":
                generator.setstate(_tuple_tree(saved["state"]))
            elif kind == "numpy_generator":
                generator.bit_generator.state = _restore_like(saved["state"], generator.bit_generator.state)
            else:
                torch: Any = importlib.import_module("torch")
                generator.set_state(torch.tensor(_torch_state_bytes(saved["state"], name), dtype=torch.uint8))


def _tuple_tree(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_tuple_tree(item) for item in value)
    return value


def _to_json_native(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("generator state contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("generator state dictionary keys must be strings")
        return {key: _to_json_native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_to_json_native(item) for item in value]

    module = type(value).__module__
    if module.startswith("numpy"):
        tolist = getattr(value, "tolist", None)
        if callable(tolist):
            return _to_json_native(tolist())
        item = getattr(value, "item", None)
        if callable(item):
            return _to_json_native(item())
    raise TypeError(f"generator state contains unsupported value {type(value).__name__}")


def _restore_like(saved: Any, template: Any) -> Any:
    """Rebuild NumPy-specific arrays/scalars using the active bit-generator state."""
    if type(template).__module__.startswith("numpy"):
        np: Any = importlib.import_module("numpy")
        if isinstance(template, np.ndarray):
            array = np.asarray(saved, dtype=template.dtype)
            if array.shape != template.shape:
                raise ValueError("NumPy RNG state array shape does not match")
            return array
        if isinstance(template, np.generic):
            return type(template)(saved)
    if isinstance(template, Mapping):
        if not isinstance(saved, Mapping) or saved.keys() != template.keys():
            raise ValueError("NumPy RNG state fields do not match")
        return {key: _restore_like(saved[key], value) for key, value in template.items()}
    if isinstance(template, tuple):
        if not isinstance(saved, list) or len(saved) != len(template):
            raise ValueError("NumPy RNG tuple state does not match")
        return tuple(_restore_like(item, template[index]) for index, item in enumerate(saved))
    if isinstance(template, list):
        if not isinstance(saved, list) or len(saved) != len(template):
            raise ValueError("NumPy RNG list state does not match")
        return [_restore_like(item, template[index]) for index, item in enumerate(saved)]
    return saved


def _torch_state_bytes(value: Any, name: str) -> list[int]:
    if not isinstance(value, list) or any(type(byte) is not int or not 0 <= byte <= 255 for byte in value):
        raise ValueError(f"saved Torch RNG bytes for {name!r} must be integers in [0, 255]")
    return value
