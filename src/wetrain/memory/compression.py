"""Memory compression strategies for WeTrain.

Provides:
- CompressedMemory: compressed representation of experiment memory.
- MemoryCompressor: configurable compression with multiple strategies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CompressedMemory:
    """Compressed representation of experiment memory.

    Stores a summary of the original entries along with metadata
    about the compression process.
    """

    entries: list[dict[str, Any]] = field(default_factory=list)
    max_entries: int = 1000
    compression_ratio: float = 0.0
    original_count: int = 0
    compressed_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "max_entries": self.max_entries,
            "compression_ratio": self.compression_ratio,
            "original_count": self.original_count,
            "compressed_count": self.compressed_count,
            "entries": self.entries,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompressedMemory":
        return cls(
            max_entries=data.get("max_entries", 1000),
            compression_ratio=data.get("compression_ratio", 0.0),
            original_count=data.get("original_count", 0),
            compressed_count=data.get("compressed_count", 0),
            entries=data.get("entries", []),
        )


class MemoryCompressor:
    """Configurable memory compression with multiple strategies.

    Strategies:
    - ``truncate``: keep only the most recent N entries.
    - ``sample``: uniformly sample N entries from the buffer.
    - ``summarize``: compute running statistics (mean, std, min, max) per metric
      and store only the summary plus the most recent entries.
    - ``tiered``: keep all recent entries, sample mid-age entries, and
      summarize old entries.

    Usage::

        compressor = MemoryCompressor(max_entries=500, strategy="tiered")
        compressed = compressor.compress(original_entries)
    """

    def __init__(
        self,
        max_entries: int = 1000,
        strategy: str = "truncate",
        sample_rate: float = 0.1,
    ) -> None:
        self.max_entries = max_entries
        self.strategy = strategy
        self.sample_rate = sample_rate

    def compress(self, entries: list[dict[str, Any]]) -> CompressedMemory:
        """Compress the given entries according to the configured strategy."""
        original_count = len(entries)
        if original_count <= self.max_entries:
            return CompressedMemory(
                entries=entries,
                max_entries=self.max_entries,
                original_count=original_count,
                compressed_count=original_count,
                compression_ratio=1.0,
            )

        if self.strategy == "truncate":
            compressed = self._truncate(entries)
        elif self.strategy == "sample":
            compressed = self._sample(entries)
        elif self.strategy == "summarize":
            compressed = self._summarize(entries)
        elif self.strategy == "tiered":
            compressed = self._tiered(entries)
        else:
            raise ValueError(f"Unknown compression strategy: {self.strategy}")

        compressed_count = len(compressed)
        return CompressedMemory(
            entries=compressed,
            max_entries=self.max_entries,
            original_count=original_count,
            compressed_count=compressed_count,
            compression_ratio=compressed_count / original_count if original_count > 0 else 1.0,
        )

    def _truncate(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Keep only the most recent max_entries entries."""
        return entries[-self.max_entries:]

    def _sample(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Uniformly sample max_entries entries."""
        import random
        n = min(self.max_entries, len(entries))
        return random.sample(entries, n)

    def _summarize(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Compute running statistics and keep only summary + recent entries."""
        # Keep the most recent 10% as raw entries
        recent_count = max(1, self.max_entries // 10)
        recent = entries[-recent_count:]

        # Compute summary statistics for all numeric fields
        summary = self._compute_summary(entries)
        return [{"__type__": "summary", "data": summary}] + recent

    def _tiered(self, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Tiered compression: all recent, sample mid-age, summarize old."""
        n = len(entries)
        # Recent tier: last 20% of max_entries
        recent_count = max(1, self.max_entries // 5)
        recent = entries[-recent_count:]

        # Mid tier: sample from the middle 60%
        mid_start = max(0, n - n // 2)
        mid_end = n - recent_count
        mid_entries = entries[mid_start:mid_end]
        mid_sample_count = max(0, self.max_entries // 5)
        if mid_entries and mid_sample_count > 0:
            import random
            mid = random.sample(mid_entries, min(mid_sample_count, len(mid_entries)))
        else:
            mid = []

        # Old tier: summarize the oldest 40%
        old_entries = entries[:mid_start]
        old_summary = self._compute_summary(old_entries) if old_entries else {}

        result = []
        if old_summary:
            result.append({"__type__": "summary", "tier": "old", "data": old_summary})
        result.extend(mid)
        result.extend(recent)
        return result

    def _compute_summary(self, entries: list[dict[str, Any]]) -> dict[str, Any]:
        """Compute summary statistics for numeric fields in entries."""
        if not entries:
            return {}

        # Collect all numeric values by key
        numeric_fields: dict[str, list[float]] = {}
        for entry in entries:
            for key, value in entry.items():
                if isinstance(value, (int, float)):
                    numeric_fields.setdefault(key, []).append(float(value))

        summary: dict[str, Any] = {}
        for key, values in numeric_fields.items():
            summary[key] = {
                "count": len(values),
                "mean": sum(values) / len(values) if values else 0.0,
                "min": min(values) if values else 0.0,
                "max": max(values) if values else 0.0,
            }
        return summary
