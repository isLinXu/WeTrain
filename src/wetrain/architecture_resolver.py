"""Architecture resolver: route-table + strategy pattern for model/loss construction and extraction.

Replaces the monolithic if-elif chains in ``TorchExperiment._extract_model_init_kwargs``
and ``TorchExperiment._extract_loss_init_kwargs`` with extensible registries so new
module or loss types can be added without touching the core class.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import nn

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

ModelExtractor = Callable[[nn.Module], dict[str, Any]]
LossExtractor = Callable[[nn.Module], dict[str, Any]]


# ---------------------------------------------------------------------------
# Model init-kwarg extractor registry
# ---------------------------------------------------------------------------

def _linear_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.Linear)
    return {
        "in_features": module.in_features,
        "out_features": module.out_features,
        "bias": module.bias is not None,
    }


def _relu_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.ReLU)
    return {"inplace": module.inplace}


def _tanh_kwargs(module: nn.Module) -> dict[str, Any]:
    return {}


def _sigmoid_kwargs(module: nn.Module) -> dict[str, Any]:
    return {}


def _leaky_relu_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.LeakyReLU)
    return {"negative_slope": module.negative_slope, "inplace": module.inplace}


def _gelu_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.GELU)
    return {"approximate": module.approximate}


def _dropout_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.Dropout)
    return {"p": module.p, "inplace": module.inplace}


def _embedding_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.Embedding)
    return {
        "num_embeddings": module.num_embeddings,
        "embedding_dim": module.embedding_dim,
        "padding_idx": module.padding_idx,
        "max_norm": module.max_norm,
        "norm_type": module.norm_type,
        "scale_grad_by_freq": module.scale_grad_by_freq,
        "sparse": module.sparse,
    }


def _flatten_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.Flatten)
    return {"start_dim": module.start_dim, "end_dim": module.end_dim}


def _layer_norm_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.LayerNorm)
    return {
        "normalized_shape": module.normalized_shape,
        "eps": module.eps,
        "elementwise_affine": module.elementwise_affine,
        "bias": module.bias is not None,
    }


def _conv2d_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.Conv2d)
    return {
        "in_channels": module.in_channels,
        "out_channels": module.out_channels,
        "kernel_size": module.kernel_size,
        "stride": module.stride,
        "padding": module.padding,
        "dilation": module.dilation,
        "groups": module.groups,
        "bias": module.bias is not None,
        "padding_mode": module.padding_mode,
    }


def _batch_norm2d_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.BatchNorm2d)
    return {
        "num_features": module.num_features,
        "eps": module.eps,
        "momentum": module.momentum,
        "affine": module.affine,
        "track_running_stats": module.track_running_stats,
    }


def _max_pool2d_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.MaxPool2d)
    return {
        "kernel_size": module.kernel_size,
        "stride": module.stride,
        "padding": module.padding,
        "dilation": module.dilation,
        "return_indices": module.return_indices,
        "ceil_mode": module.ceil_mode,
    }


def _avg_pool2d_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.AvgPool2d)
    return {
        "kernel_size": module.kernel_size,
        "stride": module.stride,
        "padding": module.padding,
        "ceil_mode": module.ceil_mode,
        "count_include_pad": module.count_include_pad,
        "divisor_override": module.divisor_override,
    }


def _sequential_kwargs(module: nn.Module) -> dict[str, Any]:
    return {}


def _identity_kwargs(module: nn.Module) -> dict[str, Any]:
    return {}


def _elu_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.ELU)
    return {"alpha": module.alpha, "inplace": module.inplace}


def _silu_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.SiLU)
    return {"inplace": module.inplace}


def _hardtanh_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.Hardtanh)
    return {"min_val": module.min_val, "max_val": module.max_val, "inplace": module.inplace}


def _conv1d_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.Conv1d)
    return {
        "in_channels": module.in_channels,
        "out_channels": module.out_channels,
        "kernel_size": module.kernel_size,
        "stride": module.stride,
        "padding": module.padding,
        "dilation": module.dilation,
        "groups": module.groups,
        "bias": module.bias is not None,
        "padding_mode": module.padding_mode,
    }


def _conv3d_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.Conv3d)
    return {
        "in_channels": module.in_channels,
        "out_channels": module.out_channels,
        "kernel_size": module.kernel_size,
        "stride": module.stride,
        "padding": module.padding,
        "dilation": module.dilation,
        "groups": module.groups,
        "bias": module.bias is not None,
        "padding_mode": module.padding_mode,
    }


def _batch_norm1d_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.BatchNorm1d)
    return {
        "num_features": module.num_features,
        "eps": module.eps,
        "momentum": module.momentum,
        "affine": module.affine,
        "track_running_stats": module.track_running_stats,
    }


def _adaptive_avg_pool2d_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.AdaptiveAvgPool2d)
    return {"output_size": module.output_size}


def _max_pool1d_kwargs(module: nn.Module) -> dict[str, Any]:
    assert isinstance(module, nn.MaxPool1d)
    return {
        "kernel_size": module.kernel_size,
        "stride": module.stride,
        "padding": module.padding,
        "dilation": module.dilation,
        "return_indices": module.return_indices,
        "ceil_mode": module.ceil_mode,
    }


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

MODEL_EXTRACTORS: dict[type[nn.Module], ModelExtractor] = {
    nn.Linear: _linear_kwargs,
    nn.ReLU: _relu_kwargs,
    nn.Tanh: _tanh_kwargs,
    nn.Sigmoid: _sigmoid_kwargs,
    nn.LeakyReLU: _leaky_relu_kwargs,
    nn.GELU: _gelu_kwargs,
    nn.ELU: _elu_kwargs,
    nn.SiLU: _silu_kwargs,
    nn.Hardtanh: _hardtanh_kwargs,
    nn.Identity: _identity_kwargs,
    nn.Dropout: _dropout_kwargs,
    nn.Embedding: _embedding_kwargs,
    nn.Flatten: _flatten_kwargs,
    nn.LayerNorm: _layer_norm_kwargs,
    nn.Conv1d: _conv1d_kwargs,
    nn.Conv2d: _conv2d_kwargs,
    nn.Conv3d: _conv3d_kwargs,
    nn.BatchNorm1d: _batch_norm1d_kwargs,
    nn.BatchNorm2d: _batch_norm2d_kwargs,
    nn.MaxPool1d: _max_pool1d_kwargs,
    nn.MaxPool2d: _max_pool2d_kwargs,
    nn.AvgPool2d: _avg_pool2d_kwargs,
    nn.AdaptiveAvgPool2d: _adaptive_avg_pool2d_kwargs,
    nn.Sequential: _sequential_kwargs,
}


# ---------------------------------------------------------------------------
# Loss init-kwarg extractor registry
# ---------------------------------------------------------------------------

def _mse_loss_kwargs(loss_fn: nn.Module) -> dict[str, Any]:
    assert isinstance(loss_fn, nn.MSELoss)
    return {"reduction": loss_fn.reduction}


def _l1_loss_kwargs(loss_fn: nn.Module) -> dict[str, Any]:
    assert isinstance(loss_fn, nn.L1Loss)
    return {"reduction": loss_fn.reduction}


def _smooth_l1_loss_kwargs(loss_fn: nn.Module) -> dict[str, Any]:
    assert isinstance(loss_fn, nn.SmoothL1Loss)
    return {"reduction": loss_fn.reduction, "beta": loss_fn.beta}


def _huber_loss_kwargs(loss_fn: nn.Module) -> dict[str, Any]:
    assert isinstance(loss_fn, nn.HuberLoss)
    return {"reduction": loss_fn.reduction, "delta": loss_fn.delta}


def _bce_with_logits_loss_kwargs(loss_fn: nn.Module) -> dict[str, Any]:
    assert isinstance(loss_fn, nn.BCEWithLogitsLoss)
    from .torch.torch_utils import _serialize_torch_value
    init_kwargs: dict[str, Any] = {"reduction": loss_fn.reduction}
    if loss_fn.weight is not None:
        init_kwargs["weight"] = _serialize_torch_value(loss_fn.weight)
    if loss_fn.pos_weight is not None:
        init_kwargs["pos_weight"] = _serialize_torch_value(loss_fn.pos_weight)
    return init_kwargs


def _cross_entropy_loss_kwargs(loss_fn: nn.Module) -> dict[str, Any]:
    assert isinstance(loss_fn, nn.CrossEntropyLoss)
    from .torch.torch_utils import _serialize_torch_value
    init_kwargs: dict[str, Any] = {
        "ignore_index": loss_fn.ignore_index,
        "reduction": loss_fn.reduction,
        "label_smoothing": loss_fn.label_smoothing,
    }
    if loss_fn.weight is not None:
        init_kwargs["weight"] = _serialize_torch_value(loss_fn.weight)
    return init_kwargs


def _nll_loss_kwargs(loss_fn: nn.Module) -> dict[str, Any]:
    assert isinstance(loss_fn, nn.NLLLoss)
    from .torch.torch_utils import _serialize_torch_value
    init_kwargs: dict[str, Any] = {
        "ignore_index": loss_fn.ignore_index,
        "reduction": loss_fn.reduction,
    }
    if loss_fn.weight is not None:
        init_kwargs["weight"] = _serialize_torch_value(loss_fn.weight)
    return init_kwargs


def _bce_loss_kwargs(loss_fn: nn.Module) -> dict[str, Any]:
    assert isinstance(loss_fn, nn.BCELoss)
    from .torch.torch_utils import _serialize_torch_value
    init_kwargs: dict[str, Any] = {"reduction": loss_fn.reduction}
    if loss_fn.weight is not None:
        init_kwargs["weight"] = _serialize_torch_value(loss_fn.weight)
    return init_kwargs


def _kldiv_loss_kwargs(loss_fn: nn.Module) -> dict[str, Any]:
    assert isinstance(loss_fn, nn.KLDivLoss)
    return {"reduction": loss_fn.reduction, "log_target": loss_fn.log_target}


LOSS_EXTRACTORS: dict[type[nn.Module], LossExtractor] = {
    nn.MSELoss: _mse_loss_kwargs,
    nn.L1Loss: _l1_loss_kwargs,
    nn.SmoothL1Loss: _smooth_l1_loss_kwargs,
    nn.HuberLoss: _huber_loss_kwargs,
    nn.BCEWithLogitsLoss: _bce_with_logits_loss_kwargs,
    nn.BCELoss: _bce_loss_kwargs,
    nn.CrossEntropyLoss: _cross_entropy_loss_kwargs,
    nn.NLLLoss: _nll_loss_kwargs,
    nn.KLDivLoss: _kldiv_loss_kwargs,
}


# ---------------------------------------------------------------------------
# Public resolver API
# ---------------------------------------------------------------------------

class ArchitectureResolver:
    """Route-table driven resolver for model and loss init-kwarg extraction.

    Users can register custom extractors for new module/loss types without
    modifying the core ``TorchExperiment`` class::

        ArchitectureResolver.register_model(MyCustomLayer, my_extractor_fn)
        ArchitectureResolver.register_loss(MyCustomLoss, my_loss_extractor_fn)
    """

    _model_extractors: dict[type[nn.Module], ModelExtractor] = dict(MODEL_EXTRACTORS)
    _loss_extractors: dict[type[nn.Module], LossExtractor] = dict(LOSS_EXTRACTORS)

    @classmethod
    def register_model(cls, module_type: type[nn.Module], extractor: ModelExtractor) -> None:
        """Register an init-kwarg extractor for a custom module type."""
        cls._model_extractors[module_type] = extractor

    @classmethod
    def register_loss(cls, loss_type: type[nn.Module], extractor: LossExtractor) -> None:
        """Register an init-kwarg extractor for a custom loss type."""
        cls._loss_extractors[loss_type] = extractor

    @classmethod
    def extract_model_kwargs(cls, module: nn.Module) -> dict[str, Any]:
        """Extract init kwargs for *module* using the registered route table."""
        extractor = cls._model_extractors.get(type(module))
        if extractor is not None:
            return extractor(module)
        raise ValueError(
            f"Execution spec export does not yet support model type: "
            f"{module.__class__.__name__}. Register an extractor with "
            f"ArchitectureResolver.register_model({module.__class__.__name__}, extractor_fn)."
        )

    @classmethod
    def extract_loss_kwargs(cls, loss_fn: nn.Module) -> dict[str, Any]:
        """Extract init kwargs for *loss_fn* using the registered route table."""
        extractor = cls._loss_extractors.get(type(loss_fn))
        if extractor is not None:
            return extractor(loss_fn)
        raise ValueError(
            f"Execution spec export does not yet support loss type: "
            f"{loss_fn.__class__.__name__}. Register an extractor with "
            f"ArchitectureResolver.register_loss({loss_fn.__class__.__name__}, extractor_fn)."
        )

    @classmethod
    def supported_model_types(cls) -> list[type[nn.Module]]:
        return sorted(cls._model_extractors.keys(), key=lambda t: t.__name__)

    @classmethod
    def supported_loss_types(cls) -> list[type[nn.Module]]:
        return sorted(cls._loss_extractors.keys(), key=lambda t: t.__name__)
