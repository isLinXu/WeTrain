"""WeTrain dashboard system — decomposed into focused sub-modules.

- ``snapshot``: DashboardSnapshot, DashboardExport, MultiRunDashboardExport, MemoryGraphDashboardExport
- ``single``: DashboardExporter
- ``memory_graph``: MemoryGraphDashboardExporter
- ``multi_run``: MultiRunDashboardExporter
- ``serve``: serve_dashboard (lightweight live-reload file server)
"""

from .memory_graph import MemoryGraphDashboardExporter
from .multi_run import MultiRunDashboardExporter
from .serve import resolve_port, serve_dashboard
from .single import DashboardExporter
from .snapshot import (
    DashboardExport,
    DashboardSnapshot,
    MemoryGraphDashboardExport,
    MultiRunDashboardExport,
)

__all__ = [
    "DashboardExport",
    "DashboardExporter",
    "DashboardSnapshot",
    "MemoryGraphDashboardExport",
    "MemoryGraphDashboardExporter",
    "MultiRunDashboardExport",
    "MultiRunDashboardExporter",
    "resolve_port",
    "serve_dashboard",
]
