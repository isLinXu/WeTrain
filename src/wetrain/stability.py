"""Stability testing for WeTrain — thin re-export shim.

.. deprecated:: v0.3.0
    This module re-exports from the ``wetrain.stability`` sub-package.
    All new code should import from ``wetrain.stability`` directly.
"""

from .stability import *  # noqa: F401,F403
from .stability import __all__  # noqa: F401
