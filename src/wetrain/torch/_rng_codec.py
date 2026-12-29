"""Pure Python/NumPy RNG capture and validation helpers for checkpoint serialization."""

from __future__ import annotations

import math
import random
from typing import Any

_UNSET: Any = object()


def numpy_random_module() -> Any | None:
    try:
        import numpy as np
    except ImportError:
        return None
    return np


def capture_numpy_rng_state(numpy_module: Any = _UNSET) -> dict[str, Any] | None:
    numpy = numpy_random_module() if numpy_module is _UNSET else numpy_module
    if numpy is None:
        return None
    algorithm, keys, position, has_gauss, cached_gaussian = numpy.random.get_state()
    return {
        "algorithm": str(algorithm),
        "keys": [int(value) for value in keys],
        "position": int(position),
        "has_gauss": int(has_gauss),
        "cached_gaussian": float(cached_gaussian),
    }


def validate_python_rng_state(state: Any) -> tuple[Any, ...]:
    if not isinstance(state, (tuple, list)) or len(state) != 3:
        raise ValueError("Checkpoint Python RNG state has an unsupported format")
    version, internal_state, gaussian = state
    if type(version) is not int or not isinstance(internal_state, (tuple, list)):
        raise ValueError("Checkpoint Python RNG state has an unsupported format")
    if any(type(value) is not int for value in internal_state):
        raise ValueError("Checkpoint Python RNG state contains invalid state values")
    if gaussian is not None and (
        isinstance(gaussian, bool)
        or not isinstance(gaussian, (int, float))
        or not math.isfinite(float(gaussian))
    ):
        raise ValueError("Checkpoint Python RNG state contains an invalid Gaussian cache")
    normalized = (version, tuple(internal_state), gaussian)
    try:
        random.Random().setstate(normalized)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Checkpoint Python RNG state is invalid") from exc
    return normalized


def validate_numpy_rng_state(
    state: Any,
    *,
    numpy_module: Any = _UNSET,
) -> dict[str, Any] | None:
    if state is None:
        return None
    if not isinstance(state, dict):
        raise ValueError("Checkpoint NumPy RNG state has an unsupported format")
    algorithm = state.get("algorithm")
    keys = state.get("keys")
    position = state.get("position")
    has_gauss = state.get("has_gauss")
    cached_gaussian = state.get("cached_gaussian")
    if not isinstance(algorithm, str) or not isinstance(keys, (tuple, list)) or len(keys) != 624:
        raise ValueError("Checkpoint NumPy RNG state has an unsupported format")
    if any(type(value) is not int or value < 0 or value > 0xFFFFFFFF for value in keys):
        raise ValueError("Checkpoint NumPy RNG state contains invalid keys")
    if type(position) is not int or not 0 <= position <= 624:
        raise ValueError("Checkpoint NumPy RNG state contains an invalid position")
    if type(has_gauss) is not int or has_gauss not in {0, 1}:
        raise ValueError("Checkpoint NumPy RNG state contains an invalid Gaussian flag")
    if (
        isinstance(cached_gaussian, bool)
        or not isinstance(cached_gaussian, (int, float))
        or not math.isfinite(float(cached_gaussian))
    ):
        raise ValueError("Checkpoint NumPy RNG state contains an invalid Gaussian cache")
    numpy = numpy_random_module() if numpy_module is _UNSET else numpy_module
    if numpy is None:
        raise ValueError("Checkpoint requires NumPy to restore its captured RNG state")
    normalized = {
        "algorithm": algorithm,
        "keys": [int(value) for value in keys],
        "position": position,
        "has_gauss": has_gauss,
        "cached_gaussian": float(cached_gaussian),
    }
    try:
        probe = numpy.random.RandomState()
        probe.set_state(
            (
                normalized["algorithm"],
                numpy.asarray(normalized["keys"], dtype=numpy.uint32),
                normalized["position"],
                normalized["has_gauss"],
                normalized["cached_gaussian"],
            )
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Checkpoint NumPy RNG state is invalid") from exc
    return normalized


__all__ = [
    "capture_numpy_rng_state",
    "numpy_random_module",
    "validate_numpy_rng_state",
    "validate_python_rng_state",
]
