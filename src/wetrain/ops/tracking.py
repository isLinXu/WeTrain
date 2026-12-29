"""WandB / TensorBoard / SwanLab metric tracking for WeTrain.

Provides:
- BaseTracker: abstract base class defining the unified tracker interface.
- WandBTracker: wraps Weights & Biases run tracking.
- TensorBoardTracker: wraps TensorBoard logging.
- SwanLabTracker: wraps SwanLab experiment tracking.
- TrackerHub: unified interface for multiple trackers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy.typing as npt


class BaseTracker(ABC):
    """Abstract base class for all metric trackers."""

    @abstractmethod
    def log_scalars(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log scalar metrics."""

    @abstractmethod
    def log_image(
        self,
        key: str,
        image: Any,
        step: int | None = None,
        caption: str | None = None,
    ) -> None:
        """Log an image."""

    @abstractmethod
    def log_table(
        self,
        key: str,
        columns: list[str],
        data: list[list[Any]],
        step: int | None = None,
    ) -> None:
        """Log a table."""

    @abstractmethod
    def log_histogram(
        self,
        key: str,
        values: Sequence[float] | npt.NDArray[Any],
        step: int | None = None,
        num_bins: int = 64,
    ) -> None:
        """Log a histogram."""

    @abstractmethod
    def log_config(self, config: dict[str, Any]) -> None:
        """Log a configuration dictionary."""

    @abstractmethod
    def finish(self) -> None:
        """Finish the tracker and release resources."""


@dataclass
class WandBTracker(BaseTracker):
    """Weights & Biases run tracking.

    Lazily initializes wandb on first log call to avoid import errors
    when wandb is not installed.
    """

    project: str = "wetrain"
    entity: str | None = None
    name: str | None = None
    tags: list[str] = field(default_factory=lambda: ["wetrain"])
    config: dict[str, Any] = field(default_factory=dict)
    mode: Literal["online", "offline", "disabled"] = "online"
    _run: Any = field(default=None, repr=False, init=False)

    def _ensure_init(self) -> None:
        if self._run is not None:
            return
        try:
            import wandb  # type: ignore[import-untyped]

            self._run = wandb.init(
                project=self.project,
                entity=self.entity,
                name=self.name,
                tags=self.tags,
                config=self.config,
                mode=self.mode,
            )
        except ImportError as err:
            raise ImportError("wandb is not installed. Run: pip install wandb") from err

    # ------------------------------------------------------------------ #
    # Backwards-compatible API
    # ------------------------------------------------------------------ #
    def log(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Legacy entry-point (kept for backward compatibility)."""
        self.log_scalars(metrics, step=step)

    # ------------------------------------------------------------------ #
    # BaseTracker interface
    # ------------------------------------------------------------------ #
    def log_scalars(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log scalar metrics to W&B."""
        self._ensure_init()
        self._run.log(metrics, step=step)

    def log_image(
        self,
        key: str,
        image: Any,
        step: int | None = None,
        caption: str | None = None,
    ) -> None:
        """Log an image to W&B."""
        self._ensure_init()
        import wandb  # type: ignore[import-untyped]

        self._run.log({key: wandb.Image(image, caption=caption)}, step=step)

    def log_table(
        self,
        key: str,
        columns: list[str],
        data: list[list[Any]],
        step: int | None = None,
    ) -> None:
        """Log a table to W&B."""
        self._ensure_init()
        import wandb  # type: ignore[import-untyped]

        table_columns: list[str | int] = list(columns)
        self._run.log({key: wandb.Table(columns=table_columns, data=data)}, step=step)

    def log_histogram(
        self,
        key: str,
        values: Sequence[float] | npt.NDArray[Any],
        step: int | None = None,
        num_bins: int = 64,
    ) -> None:
        """Log a histogram to W&B."""
        self._ensure_init()
        import numpy as np
        import wandb  # type: ignore[import-untyped]

        histogram_values: Sequence[Any] = values.tolist() if isinstance(values, np.ndarray) else values
        self._run.log({key: wandb.Histogram(histogram_values, num_bins=num_bins)}, step=step)

    def log_config(self, config: dict[str, Any]) -> None:
        """Update run configuration."""
        self._ensure_init()
        self._run.config.update(config)

    def finish(self) -> None:
        if self._run is not None:
            self._run.finish()
            self._run = None


@dataclass
class SwanLabTracker(BaseTracker):
    """SwanLab experiment tracking.

    Lazily initializes swanlab on first log call to avoid import errors
    when swanlab is not installed.
    """

    project: str = "wetrain"
    experiment_name: str | None = None
    description: str | None = None
    config: dict[str, Any] = field(default_factory=dict)
    logdir: str | Path = "swanlog"
    mode: str = "cloud"  # "cloud" | "local" | "disabled"
    _run: Any = field(default=None, repr=False, init=False)

    def _ensure_init(self) -> None:
        if self._run is not None:
            return
        try:
            import swanlab  # type: ignore[import-untyped]
        except ImportError as err:
            raise ImportError("swanlab is not installed. Run: pip install swanlab") from err

        self._run = swanlab.init(
            project=self.project,
            experiment_name=self.experiment_name,
            description=self.description,
            config=self.config,
            logdir=str(self.logdir),
            mode=self.mode,
        )

    # ------------------------------------------------------------------ #
    # BaseTracker interface
    # ------------------------------------------------------------------ #
    def log_scalars(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log scalar metrics to SwanLab."""
        self._ensure_init()
        import swanlab  # type: ignore[import-untyped]

        swanlab.log(metrics, step=step)

    def log_image(
        self,
        key: str,
        image: Any,
        step: int | None = None,
        caption: str | None = None,
    ) -> None:
        """Log an image to SwanLab."""
        self._ensure_init()
        import swanlab  # type: ignore[import-untyped]

        img = swanlab.Image(image)
        # caption is ignored if swanlab.Image does not support it directly
        swanlab.log({key: img}, step=step)

    def log_table(
        self,
        key: str,
        columns: list[str],
        data: list[list[Any]],
        step: int | None = None,
    ) -> None:
        """Log a table to SwanLab (degraded to markdown text since no native Table)."""
        self._ensure_init()
        import swanlab  # type: ignore[import-untyped]

        md = f"| {' | '.join(columns)} |\n| {' | '.join(['---'] * len(columns))} |"
        for row in data:
            md += f"\n| {' | '.join(str(c) for c in row)} |"
        swanlab.log({key: swanlab.Text(md)}, step=step)

    def log_histogram(
        self,
        key: str,
        values: Sequence[float] | npt.NDArray[Any],
        step: int | None = None,
        num_bins: int = 64,
    ) -> None:
        """Log a histogram to SwanLab (degraded to scalar list)."""
        self._ensure_init()
        import swanlab  # type: ignore[import-untyped]

        if hasattr(values, "tolist"):
            vals: list[float] = values.tolist()  # type: ignore[union-attr]
        else:
            vals = list(values)  # type: ignore[arg-type]
        swanlab.log({key: {"values": vals, "num_bins": num_bins}}, step=step)

    def log_config(self, config: dict[str, Any]) -> None:
        """Update experiment configuration."""
        self._ensure_init()
        import swanlab  # type: ignore[import-untyped]

        swanlab.config.update(config)

    def finish(self) -> None:
        if self._run is not None:
            import swanlab  # type: ignore[import-untyped]

            swanlab.finish()
            self._run = None


@dataclass
class TensorBoardTracker(BaseTracker):
    """TensorBoard logging.

    Lazily initializes SummaryWriter on first log call.
    """

    log_dir: str | Path = "runs/wetrain"
    _writer: Any = field(default=None, repr=False, init=False)

    def _ensure_init(self) -> None:
        if self._writer is not None:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as err:
            raise ImportError("tensorboard is not installed. Run: pip install tensorboard") from err

        self._writer = SummaryWriter(log_dir=str(self.log_dir))  # type: ignore[no-untyped-call]

    # ------------------------------------------------------------------ #
    # Backwards-compatible API
    # ------------------------------------------------------------------ #
    def log(self, tag: str, value: float, step: int | None = None) -> None:
        """Legacy entry-point (kept for backward compatibility)."""
        self._ensure_init()
        self._writer.add_scalar(tag, value, step or 0)

    def log_dict(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Legacy entry-point (kept for backward compatibility)."""
        self.log_scalars(metrics, step=step)

    # ------------------------------------------------------------------ #
    # BaseTracker interface
    # ------------------------------------------------------------------ #
    def log_scalars(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Log scalar metrics to TensorBoard."""
        self._ensure_init()
        for tag, value in metrics.items():
            self._writer.add_scalar(tag, value, step or 0)

    def log_image(
        self,
        key: str,
        image: Any,
        step: int | None = None,
        caption: str | None = None,
    ) -> None:
        """Log an image to TensorBoard."""
        self._ensure_init()
        import numpy as np

        # Ensure image is a numpy array; caption is ignored by TensorBoard
        img = np.array(image) if not isinstance(image, np.ndarray) else image
        self._writer.add_image(key, img, step or 0, dataformats="HWC")

    def log_table(
        self,
        key: str,
        columns: list[str],
        data: list[list[Any]],
        step: int | None = None,
    ) -> None:
        """Log a table to TensorBoard (degraded to markdown text)."""
        self._ensure_init()
        md = f"| {' | '.join(columns)} |\n| {' | '.join(['---'] * len(columns))} |"
        for row in data:
            md += f"\n| {' | '.join(str(c) for c in row)} |"
        self._writer.add_text(key, md, step or 0)

    def log_histogram(
        self,
        key: str,
        values: Sequence[float] | npt.NDArray[Any],
        step: int | None = None,
        num_bins: int = 64,
    ) -> None:
        """Log a histogram to TensorBoard."""
        self._ensure_init()
        import numpy as np

        self._writer.add_histogram(key, np.asarray(values), step or 0, bins="tensorflow")

    def log_config(self, config: dict[str, Any]) -> None:
        """Log hyper-parameters to TensorBoard (best-effort)."""
        self._ensure_init()
        try:
            self._writer.add_hparams(config, {})
        except Exception:
            # add_hparams may fail for nested dicts or unsupported types
            pass

    def finish(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None


class TrackerHub:
    """Unified interface for multiple metric trackers.

    Usage::

        hub = TrackerHub()
        hub.add(WandBTracker(project="my-project"))
        hub.add(TensorBoardTracker(log_dir="runs/exp1"))
        hub.add(SwanLabTracker(project="my-project"))
        hub.log_scalars({"loss": 0.5, "accuracy": 0.9}, step=100)
        hub.finish()
    """

    def __init__(self) -> None:
        self._trackers: list[BaseTracker] = []

    def add(self, tracker: BaseTracker) -> None:
        self._trackers.append(tracker)

    # ------------------------------------------------------------------ #
    # Backwards-compatible API
    # ------------------------------------------------------------------ #
    def log(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Legacy entry-point (maps to :meth:`log_scalars`)."""
        self.log_scalars(metrics, step=step)

    # ------------------------------------------------------------------ #
    # Unified dispatch
    # ------------------------------------------------------------------ #
    def log_scalars(self, metrics: dict[str, float], step: int | None = None) -> None:
        """Dispatch scalar logging to all registered trackers."""
        for tracker in self._trackers:
            tracker.log_scalars(metrics, step=step)

    def log_image(
        self,
        key: str,
        image: Any,
        step: int | None = None,
        caption: str | None = None,
    ) -> None:
        """Dispatch image logging to all registered trackers."""
        for tracker in self._trackers:
            try:
                tracker.log_image(key, image, step=step, caption=caption)
            except Exception:
                # Gracefully skip trackers that do not support images
                pass

    def log_table(
        self,
        key: str,
        columns: list[str],
        data: list[list[Any]],
        step: int | None = None,
    ) -> None:
        """Dispatch table logging to all registered trackers."""
        for tracker in self._trackers:
            try:
                tracker.log_table(key, columns, data, step=step)
            except Exception:
                pass

    def log_histogram(
        self,
        key: str,
        values: Sequence[float] | npt.NDArray[Any],
        step: int | None = None,
        num_bins: int = 64,
    ) -> None:
        """Dispatch histogram logging to all registered trackers."""
        for tracker in self._trackers:
            try:
                tracker.log_histogram(key, values, step=step, num_bins=num_bins)
            except Exception:
                pass

    def log_config(self, config: dict[str, Any]) -> None:
        """Dispatch config logging to all registered trackers."""
        for tracker in self._trackers:
            try:
                tracker.log_config(config)
            except Exception:
                pass

    def finish(self) -> None:
        for tracker in self._trackers:
            tracker.finish()
