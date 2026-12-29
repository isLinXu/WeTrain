"""Deprecated compatibility re-export shim; use ``wetrain.torch.multi_gpu`` instead."""

from ..torch.multi_gpu import FSDPSetupConfig, MultiGPUConfig, cleanup_ddp, setup_ddp, setup_fsdp

__all__ = [
    'MultiGPUConfig',
    'FSDPSetupConfig',
    'setup_ddp',
    'setup_fsdp',
    'cleanup_ddp',
]
