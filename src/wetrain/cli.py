"""CLI entry point for WeTrain — thin re-export shim.

.. deprecated:: v0.3.0
    This module re-exports from the ``wetrain.cli`` sub-package.
    All new code should import from ``wetrain.cli`` directly.
"""

from .cli import *  # noqa: F401,F403
from .cli import __all__  # noqa: F401
