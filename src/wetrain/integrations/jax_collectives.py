"""JAX multi-process transport for WeTrain's small foreign control objects."""
from __future__ import annotations

import pickle
from importlib import import_module
from typing import Any

_DEFAULT_MAX_PAYLOAD_BYTES = 64 * 1024 * 1024


class JaxDistributedCollective:
    """Implement ``ForeignCollective`` using initialized JAX process collectives.

    The adapter length-prefixes trusted Python control objects into fixed-shape
    byte arrays because JAX's multi-host helpers gather and broadcast array
    pytrees whose shapes must agree across processes. It synchronizes only
    WeTrain control state; JAX remains responsible for model/gradient sharding,
    optimizer execution, and native checkpointing.

    Construct this after ``jax.distributed.initialize()`` on every process.
    Control payloads are pickled and limited to 64 MiB by default.
    Each operation checks process-local payload limits and broadcast source ranks
    before transferring payload bytes, so configuration drift fails collectively.
    """

    def __init__(self, *, max_payload_bytes: int = _DEFAULT_MAX_PAYLOAD_BYTES) -> None:
        if type(max_payload_bytes) is not int or max_payload_bytes <= 0:
            raise ValueError("max_payload_bytes must be a positive integer")
        try:
            self._jax = import_module("jax")
            self._numpy = import_module("numpy")
            self._multihost = import_module("jax.experimental.multihost_utils")
        except ImportError as exc:
            raise ImportError("JaxDistributedCollective requires the optional JAX extra") from exc

        self._rank = int(self._jax.process_index())
        self._world_size = int(self._jax.process_count())
        if self._world_size <= 0 or self._rank < 0 or self._rank >= self._world_size:
            raise ValueError("JAX process rank must be within a positive process count")
        self.max_payload_bytes = max_payload_bytes

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    def all_gather_object(self, value: Any) -> list[Any]:
        """Gather one picklable value from every process in process-index order."""
        payload = self._serialize(value)
        np = self._numpy
        metadata = np.asarray(
            self._multihost.process_allgather(
                np.asarray([len(payload), self.max_payload_bytes], dtype=np.int64)
            ),
            dtype=np.int64,
        ).reshape(-1)
        if metadata.size != self.world_size * 2:
            raise ValueError("JAX process_allgather returned invalid payload metadata")
        metadata = metadata.reshape((self.world_size, 2))
        sizes = [int(length) for length in metadata[:, 0]]
        limits = [int(limit) for limit in metadata[:, 1]]
        if any(limit <= 0 for limit in limits):
            raise ValueError("JAX process all-gather received an invalid max_payload_bytes value")
        if len(set(limits)) != 1:
            raise ValueError(f"JAX process all-gather max_payload_bytes mismatch across ranks: {limits}")
        if any(size <= 0 or size > limits[0] for size in sizes):
            raise ValueError("JAX process all-gather payload length is invalid or exceeds max_payload_bytes")

        width = max(sizes)
        local_bytes = np.zeros(width, dtype=np.uint8)
        local_bytes[: len(payload)] = np.frombuffer(payload, dtype=np.uint8)
        gathered = np.asarray(self._multihost.process_allgather(local_bytes), dtype=np.uint8)
        if gathered.size != self.world_size * width:
            raise ValueError("JAX process_allgather returned an invalid payload shape")
        gathered = gathered.reshape((self.world_size, width))
        packets = [self._deserialize(gathered[rank, :sizes[rank]].tobytes()) for rank in range(self.world_size)]
        failures = [f"rank {rank}: {packet['error']}" for rank, packet in enumerate(packets) if not packet["ok"]]
        if failures:
            raise ValueError(f"JAX collective could not serialize gathered control objects: {'; '.join(failures)}")
        return [packet["value"] for packet in packets]

    def broadcast_object(self, value: Any, *, src: int = 0) -> Any:
        """Broadcast one picklable value from ``src`` to every process."""
        valid_source = type(src) is int and 0 <= src < self.world_size
        source_rank = src if valid_source else -1
        is_source = valid_source and self.rank == source_rank
        payload = self._serialize(value) if is_source else b""
        np = self._numpy
        metadata = np.asarray(
            self._multihost.process_allgather(
                np.asarray(
                    [len(payload), self.max_payload_bytes, source_rank, int(valid_source)],
                    dtype=np.int64,
                )
            ),
            dtype=np.int64,
        ).reshape(-1)
        if metadata.size != self.world_size * 4:
            raise ValueError("JAX process_allgather returned invalid broadcast metadata")
        metadata = metadata.reshape((self.world_size, 4))
        lengths = [int(length) for length in metadata[:, 0]]
        limits = [int(limit) for limit in metadata[:, 1]]
        source_ranks = [int(rank) for rank in metadata[:, 2]]
        valid_flags = [int(valid) for valid in metadata[:, 3]]
        if any(flag != 1 for flag in valid_flags) or len(set(source_ranks)) != 1:
            raise ValueError(f"JAX broadcast src must be valid and identical across ranks: {source_ranks}")
        if any(limit <= 0 for limit in limits):
            raise ValueError("JAX broadcast received an invalid max_payload_bytes value")
        if len(set(limits)) != 1:
            raise ValueError(f"JAX broadcast max_payload_bytes mismatch across ranks: {limits}")
        source_rank = source_ranks[0]
        length = lengths[source_rank]
        if length <= 0 or length > limits[0]:
            raise ValueError("JAX broadcast payload length is invalid or exceeds max_payload_bytes")

        wire = np.zeros(length, dtype=np.uint8)
        if is_source:
            wire[:] = np.frombuffer(payload, dtype=np.uint8)
        received = np.asarray(
            self._multihost.broadcast_one_to_all(wire, is_source=is_source),
            dtype=np.uint8,
        ).reshape(-1)
        if received.size != length:
            raise ValueError("JAX broadcast returned an invalid payload shape")
        packet = self._deserialize(received.tobytes())
        if not packet["ok"]:
            raise ValueError(f"JAX collective could not serialize broadcast control object: {packet['error']}")
        return packet["value"]

    def _serialize(self, value: Any) -> bytes:
        try:
            packet = {"ok": True, "value": value}
            payload = pickle.dumps(packet, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:  # noqa: BLE001 - report serialization failure collectively.
            packet = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            payload = pickle.dumps(packet, protocol=pickle.HIGHEST_PROTOCOL)
        if len(payload) > self.max_payload_bytes:
            packet = {
                "ok": False,
                "error": f"serialized payload of {len(payload)} bytes exceeds {self.max_payload_bytes} bytes",
            }
            payload = pickle.dumps(packet, protocol=pickle.HIGHEST_PROTOCOL)
        return payload

    @staticmethod
    def _deserialize(payload: bytes) -> dict[str, Any]:
        packet = pickle.loads(payload)
        if not isinstance(packet, dict) or type(packet.get("ok")) is not bool:
            raise ValueError("JAX collective received an invalid control packet")
        if packet["ok"] and "value" not in packet:
            raise ValueError("JAX collective received a control packet without a value")
        if not packet["ok"] and not isinstance(packet.get("error"), str):
            raise ValueError("JAX collective received a malformed serialization error")
        return packet


__all__ = ["JaxDistributedCollective"]
