"""TorchExperiment — experiment subclass wiring native PyTorch components.

.. deprecated:: v0.3.0
    Re-exports from the canonical ``wetrain.torch.torch_backend`` to eliminate
    code duplication. The previous standalone copy had an incomplete ``run()``
    (missing Runtime/EventLog imports) and a less complete spec extractor.
    Kept for ``from wetrain.backends import TorchExperiment`` compatibility.
"""

from __future__ import annotations

from ..torch.torch_backend import TorchExperiment

__all__ = ["TorchExperiment"]
