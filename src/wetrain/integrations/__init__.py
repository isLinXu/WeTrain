"""Foreign-framework integration helpers for WeTrain.

These adapters keep the external trainer in control of the training step while
WeTrain observes metrics, runs agents, and applies *safe* mutations (primarily
learning-rate sync). They intentionally do not replace YOLO / LLaMA-Factory /
Unsloth / MS-Swift / HuggingFace Trainer loops.
"""

from __future__ import annotations

from ._work_units import ForeignStepContext, StepDataExtractor, WorkUnit
from .accelerate import (
    AccelerateControlAdapter,
    build_accelerate_adapter,
    normalize_accelerate_metrics,
)
from .areal import (
    AReaLControlAdapter,
    build_areal_adapter,
    normalize_areal_metrics,
)
from .auto_attach import SUPPORTED_FRAMEWORKS, auto_attach, detect_framework
from .axolotl import (
    AxolotlControlCallback,
    build_axolotl_callback,
    normalize_axolotl_metrics,
)
from .collectives import ForeignCollective
from .deepspeed import (
    DeepSpeedControlAdapter,
    build_deepspeed_adapter,
    normalize_deepspeed_metrics,
)
from .diffusers import (
    DiffusersControlAdapter,
    build_diffusers_adapter,
    normalize_diffusers_metrics,
)
from .foreign import AppliedMutation, ForeignTrainerAdapter
from .hf_trainer import (
    HFTrainerWeTrainCallback,
    HoldLRScheduler,
    attach_hf_trainer_callback,
    build_hf_trainer_callback,
)
from .jax_collectives import JaxDistributedCollective
from .keras import KerasWeTrainCallback, build_keras_callback, keras_learning_rate_binding
from .lerobot import (
    LeRobotControlAdapter,
    build_lerobot_adapter,
    normalize_lerobot_metrics,
)
from .lightning import MetricExtractor, build_lightning_callback
from .llamafactory import LLaMAFactoryWeTrainCallback, build_llamafactory_callback
from .megatron import (
    MegatronControlAdapter,
    build_megatron_adapter,
    normalize_megatron_metrics,
)
from .mlx_lm import (
    MLXLMControlAdapter,
    build_mlx_lm_adapter,
    mlx_optimizer_lr_binding,
    normalize_mlx_metrics,
)
from .monitor import TrainingMonitor, attach
from .ms_swift import (
    SWIFT_CALLBACK_KEY,
    MSSwiftWeTrainCallback,
    attach_ms_swift_callback,
    build_ms_swift_callback,
    make_ms_swift_callback_class,
    register_ms_swift_callback,
)
from .openrlhf import (
    OpenRLHFControlAdapter,
    build_openrlhf_adapter,
    normalize_openrlhf_metrics,
)
from .optax import OptaxLoopAdapter, optax_learning_rate_binding
from .protection import TrainingGuard, protect
from .pytorch import PyTorchLoopAdapter
from .pytrio import (
    PyTRIOAdamParams,
    PyTRIOControlAdapter,
    build_pytrio_adapter,
    extract_pytrio_metrics,
    pytrio_learning_rate_binding,
)
from .ray_train import (
    RayTrainControlAdapter,
    build_ray_train_adapter,
    normalize_ray_train_metrics,
)
from .research_runner import ForeignTrialConfig, foreign_trial_runner, run_foreign_autotrain
from .slime import (
    SlimeControlAdapter,
    build_slime_adapter,
    normalize_slime_metrics,
)
from .torchtitan import (
    TorchTitanControlAdapter,
    build_torchtitan_adapter,
    normalize_torchtitan_metrics,
)
from .torchtune import (
    TorchTuneControlAdapter,
    build_torchtune_adapter,
    normalize_torchtune_metrics,
)
from .trl import TRLControlCallback, build_trl_callback, normalize_trl_metrics
from .tunix import (
    TunixControlAdapter,
    build_tunix_adapter,
    normalize_tunix_metrics,
)
from .twinkle import (
    TwinkleAdamParams,
    TwinkleControlAdapter,
    build_twinkle_adapter,
    extract_twinkle_metrics,
    normalize_twinkle_metrics,
)
from .unsloth import UnslothWeTrainCallback, attach_unsloth_callback, build_unsloth_callback
from .verl import (
    VeRLControlAdapter,
    build_verl_adapter,
    normalize_verl_metrics,
    verl_config_lr_binding,
)
from .yolo import (
    YOLOWeTrainCallbacks,
    attach_yolo_callbacks,
    build_yolo_adapter,
    normalize_yolo_metrics,
    objective_direction,
    select_yolo_objective,
)

__all__ = [
    "AReaLControlAdapter",
    "AccelerateControlAdapter",
    "AppliedMutation",
    "AxolotlControlCallback",
    "DeepSpeedControlAdapter",
    "DiffusersControlAdapter",
    "ForeignCollective",
    "ForeignTrainerAdapter",
    "ForeignTrialConfig",
    "ForeignStepContext",
    "JaxDistributedCollective",
    "KerasWeTrainCallback",
    "LeRobotControlAdapter",
    "HFTrainerWeTrainCallback",
    "HoldLRScheduler",
    "LLaMAFactoryWeTrainCallback",
    "MegatronControlAdapter",
    "MetricExtractor",
    "MLXLMControlAdapter",
    "MSSwiftWeTrainCallback",
    "OpenRLHFControlAdapter",
    "PyTRIOAdamParams",
    "PyTRIOControlAdapter",
    "PyTorchLoopAdapter",
    "RayTrainControlAdapter",
    "OptaxLoopAdapter",
    "optax_learning_rate_binding",
    "pytrio_learning_rate_binding",
    "SWIFT_CALLBACK_KEY",
    "SUPPORTED_FRAMEWORKS",
    "SlimeControlAdapter",
    "StepDataExtractor",
    "TRLControlCallback",
    "TorchTitanControlAdapter",
    "TorchTuneControlAdapter",
    "TunixControlAdapter",
    "TwinkleAdamParams",
    "TwinkleControlAdapter",
    "UnslothWeTrainCallback",
    "VeRLControlAdapter",
    "WorkUnit",
    "YOLOWeTrainCallbacks",
    "TrainingGuard",
    "protect",
    "TrainingMonitor",
    "attach",
    "attach_hf_trainer_callback",
    "auto_attach",
    "build_accelerate_adapter",
    "build_areal_adapter",
    "build_axolotl_callback",
    "build_deepspeed_adapter",
    "build_diffusers_adapter",
    "build_keras_callback",
    "build_lerobot_adapter",
    "attach_ms_swift_callback",
    "attach_unsloth_callback",
    "attach_yolo_callbacks",
    "build_hf_trainer_callback",
    "build_lightning_callback",
    "build_llamafactory_callback",
    "build_megatron_adapter",
    "build_mlx_lm_adapter",
    "build_ms_swift_callback",
    "build_openrlhf_adapter",
    "build_pytrio_adapter",
    "build_ray_train_adapter",
    "build_slime_adapter",
    "build_torchtitan_adapter",
    "build_torchtune_adapter",
    "build_trl_callback",
    "build_tunix_adapter",
    "build_twinkle_adapter",
    "build_unsloth_callback",
    "build_verl_adapter",
    "build_yolo_adapter",
    "detect_framework",
    "extract_pytrio_metrics",
    "extract_twinkle_metrics",
    "keras_learning_rate_binding",
    "foreign_trial_runner",
    "make_ms_swift_callback_class",
    "mlx_optimizer_lr_binding",
    "register_ms_swift_callback",
    "normalize_accelerate_metrics",
    "normalize_areal_metrics",
    "normalize_axolotl_metrics",
    "normalize_deepspeed_metrics",
    "normalize_diffusers_metrics",
    "normalize_lerobot_metrics",
    "normalize_megatron_metrics",
    "normalize_mlx_metrics",
    "normalize_openrlhf_metrics",
    "normalize_ray_train_metrics",
    "normalize_slime_metrics",
    "normalize_torchtitan_metrics",
    "normalize_torchtune_metrics",
    "normalize_trl_metrics",
    "normalize_tunix_metrics",
    "normalize_twinkle_metrics",
    "normalize_verl_metrics",
    "normalize_yolo_metrics",
    "objective_direction",
    "select_yolo_objective",
    "run_foreign_autotrain",
    "verl_config_lr_binding",
]
