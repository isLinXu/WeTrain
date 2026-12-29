"""Deprecated compatibility re-export shim; use ``wetrain.memory.compression`` instead."""

from ..memory.compression import CompressedMemory, MemoryCompressor

__all__ = [
    'CompressedMemory',
    'MemoryCompressor',
]
