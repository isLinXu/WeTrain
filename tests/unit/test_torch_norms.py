"""Numerical telemetry must describe the original dense or sparse tensors."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

import math

import pytest
import torch
from torch import nn

from wetrain.torch.torch_utils import _gradient_norm, _parameter_norm, _tensor_l2_norm


@pytest.mark.parametrize('dtype,values', [
    (torch.float16, [300., -400.]),
    (torch.float16, [1.e-4, -2.e-4]),
    (torch.float16, [65504., 65504.]),
    (torch.bfloat16, [1.e20, -2.e20]),
    (torch.bfloat16, [1.e-30, -2.e-30]),
    (torch.float32, [3.e38, -3.e38]),
    (torch.float32, [1.e-38, -2.e-38]),
    (torch.float64, [1.e300, -2.e300]),
    (torch.float64, [1.e-300, -2.e-300]),
])
def test_parameter_and_gradient_norms_preserve_finite_ranges(dtype, values):
    parameter = nn.Parameter(torch.tensor(values, dtype=dtype))
    parameter.grad = parameter.detach().clone()
    original = parameter.detach().clone()
    grad = parameter.grad
    reference = math.hypot(*original.tolist())
    assert _parameter_norm([parameter]) == pytest.approx(reference, rel=2.e-6, abs=0.)
    assert _gradient_norm([parameter]) == pytest.approx(reference, rel=2.e-6, abs=0.)
    torch.testing.assert_close(parameter, original, rtol=0, atol=0)
    torch.testing.assert_close(parameter.grad, original, rtol=0, atol=0)
    assert parameter.dtype == dtype and parameter.grad is grad


def test_empty_zero_missing_and_mixed_parameter_gradients():
    empty = nn.Parameter(torch.empty(0, dtype=torch.float16))
    unused = nn.Parameter(torch.tensor([12.], dtype=torch.float32))
    used = nn.Parameter(torch.tensor([3., 4.], dtype=torch.float64))
    used.grad = torch.zeros_like(used)
    assert _gradient_norm(iter([empty, unused, used])) == 0.
    assert _parameter_norm(iter([empty, unused, used])) == 13.
    assert _parameter_norm([]) == _gradient_norm([]) == 0.


def test_parameter_aggregation_does_not_square_large_or_small_norms_in_python():
    for scale in (1.e300, 1.e-300):
        parameters = [nn.Parameter(torch.tensor([scale * value], dtype=torch.float64)) for value in (3., 4.)]
        assert _parameter_norm(iter(parameters)) == pytest.approx(scale * 5, abs=0.)


@pytest.mark.parametrize('dtype', [torch.complex64, torch.complex128])
def test_complex_values_use_real_and_imaginary_components_and_accept_conjugate_views(dtype):
    scale = 1.e38 if dtype == torch.complex64 else 1.e300
    tensor = torch.tensor([complex(scale, -scale), complex(0, scale)], dtype=dtype)
    expected = math.hypot(*(component for value in tensor.tolist() for component in (value.real, value.imag)))
    parameter = nn.Parameter(tensor)
    parameter.grad = tensor.conj()
    assert _parameter_norm([parameter]) == pytest.approx(expected, rel=2.e-6)
    assert _gradient_norm([parameter]) == pytest.approx(expected, rel=2.e-6)
    assert parameter.grad.is_conj()


@pytest.mark.parametrize('values,expected', [([float('inf')], 'inf'), ([float('-inf')], 'inf'),
                                            ([float('nan')], 'nan'), ([float('inf'), float('nan')], 'nan')])
def test_real_nonfinite_values_are_not_hidden(values, expected):
    parameters = [nn.Parameter(torch.tensor([value])) for value in values]
    for parameter in parameters:
        parameter.grad = parameter.detach().clone()
    for actual in (_gradient_norm(parameters), _parameter_norm(parameters)):
        assert math.isnan(actual) if expected == 'nan' else actual == math.inf


@pytest.mark.parametrize('dtype,values', [(torch.float16, [60000., 60000., -60000.]),
                                        (torch.float32, [3.e38, 3.e38, -3.e38]),
                                        (torch.float64, [1.e300, 1.e300, -1.e300])])
def test_duplicate_sparse_indices_are_combined_after_scaling_without_densifying(dtype, values, monkeypatch):
    # A billion-entry embedding gradient represented by three stored scalars.
    gradient = torch.sparse_coo_tensor([[7, 7, 7]], torch.tensor(values, dtype=dtype), (10**9,))
    original_values = gradient._values().clone()
    reference = abs(math.fsum(original_values.tolist()))
    monkeypatch.setattr(torch.Tensor, 'to_dense', lambda *args, **kwargs: pytest.fail('Must not densify'))
    assert _tensor_l2_norm(gradient) == pytest.approx(reference, rel=2.e-6)
    assert not gradient.is_coalesced()
    torch.testing.assert_close(gradient._values(), original_values)


def test_sparse_cancellation_empty_and_complex_values():
    cancelled = torch.sparse_coo_tensor([[0, 0]], [3., -3.], (5,))
    assert _tensor_l2_norm(cancelled) == 0.
    assert _tensor_l2_norm(torch.sparse_coo_tensor(torch.empty(1, 0, dtype=torch.long), [], (5,))) == 0.
    complex_values = torch.tensor([3.+4.j, 2.-1.j, -1.+2.j])
    sparse = torch.sparse_coo_tensor([[0, 0, 1]], complex_values, (3,))
    assert _tensor_l2_norm(sparse) == pytest.approx(math.sqrt(39.))


@pytest.mark.parametrize('layout', [torch.sparse_csr, torch.sparse_csc, torch.sparse_bsr, torch.sparse_bsc])
def test_compressed_sparse_values_match_dense_reference(layout):
    dense = torch.tensor([[3., 0.], [0., 4.]])
    kwargs = {'blocksize': (1, 1)} if layout in (torch.sparse_bsr, torch.sparse_bsc) else {}
    sparse = dense.to_sparse(layout=layout, **kwargs)
    assert _tensor_l2_norm(sparse) == pytest.approx(5.)


def test_compressed_sparse_duplicate_indices_are_not_treated_as_independent_entries():
    sparse = torch.sparse_csr_tensor(torch.tensor([0, 2, 2]), torch.tensor([0, 0]),
                                     torch.tensor([3., 4.]), size=(2, 2))
    assert _tensor_l2_norm(sparse) == pytest.approx(7.)


def test_noncontiguous_dense_tensor():
    tensor = torch.arange(12., dtype=torch.float32).reshape(3, 4).T
    assert not tensor.is_contiguous()
    assert _tensor_l2_norm(tensor) == pytest.approx(math.hypot(*tensor.reshape(-1).tolist()))


@pytest.mark.parametrize('name', ['float8_e4m3fn', 'float8_e5m2'])
def test_float8_storage_is_promoted_before_unsupported_reductions(name):
    dtype = getattr(torch, name, None)
    if dtype is None:
        pytest.skip(f'{name} is unavailable in this Torch version')
    tensor = torch.tensor([300., 1., -100.]).to(dtype)
    original = tensor.float().clone()
    assert _tensor_l2_norm(tensor) == pytest.approx(math.hypot(*original.tolist()), rel=2.e-6)
    torch.testing.assert_close(tensor.float(), original, rtol=0, atol=0)
