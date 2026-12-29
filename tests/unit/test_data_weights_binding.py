from __future__ import annotations

import pytest

from wetrain import DataWeightsBinding


def test_data_weights_binding_normalizes_writes_and_reads_back_native_values():
    native = {"easy": 4.0, "hard": 0.0}
    writes: list[dict[str, float]] = []

    def write(value: dict[str, float]) -> None:
        writes.append(dict(value))
        native.update(value)

    binding = DataWeightsBinding(
        read=lambda: native,
        write=write,
        target="trainer.source_sampler.weights",
    )

    applied = binding.apply({"easy": 1.0, "hard": 3.0})

    assert writes == [{"easy": 0.25, "hard": 0.75}]
    assert applied == {"easy": 0.25, "hard": 0.75}
    assert binding.current() == applied


@pytest.mark.parametrize(
    "value",
    [None, [], {"easy": True}, {"easy": float("nan")}, {1: 1.0, "1": 2.0}],
)
def test_data_weights_binding_rejects_invalid_mappings(value):
    binding = DataWeightsBinding(read=lambda: {}, write=lambda _value: None)

    with pytest.raises(ValueError):
        binding.apply(value)


def test_data_weights_binding_rejects_a_native_readback_mismatch():
    native = {"easy": 1.0, "hard": 0.0}
    binding = DataWeightsBinding(read=lambda: native, write=lambda _value: None)

    with pytest.raises(ValueError, match="readback does not match"):
        binding.apply({"easy": 0.0, "hard": 1.0})


def test_data_weight_normalization_avoids_overflow_for_large_finite_inputs():
    native: dict[str, float] = {}
    writes: list[dict[str, float]] = []

    def write(value: dict[str, float]) -> None:
        writes.append(dict(value))
        native.update(value)

    binding = DataWeightsBinding(
        read=lambda: native,
        write=write,
    )

    assert binding.apply({"left": 1e308, "right": 1e308}) == {"left": 0.5, "right": 0.5}
    assert writes == [{"left": 0.5, "right": 0.5}]
