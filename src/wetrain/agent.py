"""Agent system for WeTrain — thin re-export shim.

.. deprecated:: v0.3.0
    This module re-exports from the ``wetrain.agents`` sub-package.
    All new code should import from ``wetrain.agents`` directly.
"""

from .agents import *  # noqa: F401,F403
from .agents import __all__  # noqa: F401
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

_warn_flat_shim_import("wetrain.agent", "wetrain.agents")
del _warn_flat_shim_import
