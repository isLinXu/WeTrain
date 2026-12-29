"""Dashboard system for WeTrain — thin re-export shim.

.. deprecated:: v0.3.0
    This module re-exports from the ``wetrain.dashboard`` sub-package.
    All new code should import from ``wetrain.dashboard`` directly.
"""

from .dashboard import *  # noqa: F401,F403
from .dashboard import __all__  # noqa: F401
