from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import torch
    from torch import nn

try:
    import torch
    from torch import nn
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False

if _HAS_TORCH:
    class LoRALinear(nn.Module):  # type: ignore[misc, unused-ignore]
        """Minimal LoRA wrapper for `nn.Linear`."""

        def __init__(self, base: nn.Linear, rank: int = 2, alpha: float = 1.0, *,
                     freeze_base: bool = True, initialize: bool = True) -> None:
            super().__init__()
            self.base = base
            self.rank = rank
            self.alpha = alpha
            self.scaling = alpha / float(rank)

            if freeze_base:
                self.base.weight.requires_grad = False
                if self.base.bias is not None:
                    self.base.bias.requires_grad = False

            self.lora_a = nn.Parameter(base.weight.new_empty(rank, base.in_features))
            self.lora_b = nn.Parameter(base.weight.new_empty(base.out_features, rank))
            if initialize:
                nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
                nn.init.zeros_(self.lora_b)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            base_out = self.base(inputs)
            delta = (inputs @ self.lora_a.t()) @ self.lora_b.t()
            return cast(torch.Tensor, base_out + (delta * self.scaling))
else:
    class LoRALinear:  # type: ignore[no-redef]
        """Stub for LoRALinear when torch is not installed."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "torch is required for LoRALinear. Install with: pip install torch"
            )

        def forward(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "torch is required for LoRALinear. Install with: pip install torch"
            )


@dataclass(slots=True)
class AdapterSpec:
    module_names: list[str]
    rank: int = 2
    alpha: float = 1.0
