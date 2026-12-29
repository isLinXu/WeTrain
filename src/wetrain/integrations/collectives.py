"""Framework-neutral object collectives for distributed foreign training loops."""
from __future__ import annotations

from typing import Any, Protocol, cast, runtime_checkable


@runtime_checkable
class ForeignCollective(Protocol):
    """Small process-group contract used to synchronize WeTrain control state.

    Implementations must call collectives in the same order on every rank,
    return gathered values in rank order, and support the small Python control
    payloads passed to object gather/broadcast.
    This protocol synchronizes WeTrain decisions and status; it does not sync
    model gradients, parameters, optimizer updates, or framework checkpoints.
    """

    @property
    def rank(self) -> int: ...

    @property
    def world_size(self) -> int: ...

    def all_gather_object(self, value: Any) -> list[Any]: ...

    def broadcast_object(self, value: Any, *, src: int = 0) -> Any: ...


def validate_foreign_collective(collective: ForeignCollective) -> tuple[int, int]:
    """Validate the rank metadata and object-collective methods once per use."""
    for name in ("all_gather_object", "broadcast_object"):
        if not callable(getattr(collective, name, None)):
            raise TypeError(f"distributed_collective must provide callable {name}()")
    rank = getattr(collective, "rank", None)
    world_size = getattr(collective, "world_size", None)
    if type(rank) is not int or type(world_size) is not int:
        raise TypeError("distributed_collective rank and world_size must be integers")
    if world_size <= 0 or rank < 0 or rank >= world_size:
        raise ValueError("distributed_collective rank must be within a positive world_size")
    return rank, world_size


class TorchDistributedCollective:
    """Adapt an initialized ``torch.distributed`` module to ForeignCollective."""

    def __init__(self, dist: Any) -> None:
        self._dist = dist

    @property
    def rank(self) -> int:
        return int(self._dist.get_rank())

    @property
    def world_size(self) -> int:
        return int(self._dist.get_world_size())

    def all_gather_object(self, value: Any) -> list[Any]:
        gathered: list[Any] = [None] * self.world_size
        self._dist.all_gather_object(gathered, value)
        return gathered

    def broadcast_object(self, value: Any, *, src: int = 0) -> Any:
        wire: list[Any] = [value]
        self._dist.broadcast_object_list(wire, src=src)
        return wire[0]


def adapt_collective(value: Any) -> ForeignCollective:
    """Accept the public protocol or adapt a Torch distributed module.

    The Torch-shaped fallback preserves the private ControlStepSync constructor
    used by existing tests and internal callers. Public adapter configuration
    should pass a ForeignCollective instance.
    """
    if callable(getattr(value, "all_gather_object", None)) and callable(
        getattr(value, "broadcast_object", None)
    ):
        validate_foreign_collective(value)
        return cast(ForeignCollective, value)
    if (
        callable(getattr(value, "get_rank", None))
        and callable(getattr(value, "get_world_size", None))
        and callable(getattr(value, "all_gather_object", None))
        and callable(getattr(value, "broadcast_object_list", None))
    ):
        adapted = TorchDistributedCollective(value)
        validate_foreign_collective(adapted)
        return adapted
    raise TypeError("collective must implement ForeignCollective")


__all__ = ["ForeignCollective", "validate_foreign_collective"]
