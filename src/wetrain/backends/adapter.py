"""TorchRuntimeAdapter — core training step logic.

.. deprecated:: v0.3.0
    Re-exports from the canonical ``wetrain.torch.torch_adapter`` to eliminate
    code duplication. The previous standalone copy diverged from the source
    of truth. Kept for ``from wetrain.backends import TorchRuntimeAdapter``
    compatibility.
"""

from __future__ import annotations

from ..torch.torch_adapter import TorchRuntimeAdapter

__all__ = ["TorchRuntimeAdapter"]
