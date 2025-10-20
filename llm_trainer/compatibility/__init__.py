"""
Compatibility layer for backward compatibility.

This module provides backward compatibility for existing imports
after the restructuring of the llm_trainer package.
"""

# Core training components - backward compatibility
from ..core.trainer import Trainer
from ..core.sft_trainer import SFTTrainer
from ..core.dpo_trainer import DPOTrainer
from ..core.grpo_trainer import GRPOTrainer
from ..core import train_configs
from ..core.train_configs import (
    TrainConfigBase,
    TrainConfig,
    SFTTrainConfig,
    DPOTrainConfig,
    GRPOTrainConfig,
    DPOConfig,
    GRPOConfig
)

# Optimization components - backward compatibility
from ..optimization import create_optimizer, OptimizerFactory
from ..optimization import create_lr_scheduler, LRScheduler

# Re-export scheduler classes
from ..optimization.schedulers import (
    NoneLRScheduler,
    WarmupCosineAnnealingLRScheduler,
    LinearWarmupLinearDecayLRScheduler,
    InverseSquareRootDecayLRScheduler
)

# Distributed training - backward compatibility
from ..distributed.parallel import Parallel, DsParallel
from ..distributed.checkpoint import (
    save_checkpoint,
    load_checkpoint,
    load_checkpoint_for_eval,
    save_best_checkpoint,
    save_ds_checkpoint,
    load_ds_checkpoint,
    load_ds_checkpoint_for_eval,
    save_steps,
    load_steps
)
# Note: get_partition_utils function doesn't exist, removing import

# Infrastructure - backward compatibility
from ..infrastructure.tools import TrainerTools
from ..infrastructure.tokenizer import Tokenizer as TokenizerManager
from ..infrastructure.log import log, get_log_dir
from ..infrastructure.train_args_converter import TrainArgsConverter

# Optimizers - backward compatibility
from ..optimization.optimizers.sophia import SophiaG
from ..optimization.optimizers.lion_pytorch import Lion

# Evaluation - backward compatibility
# Note: eval_model function doesn't exist, removing import
# Note: GenerationUtils class doesn't exist, removing import
from ..evaluation.generate_utils import streaming_generate, generate

# Utilities - backward compatibility
from ..utils.utils import (
    get_trainable_params,
    autocast,
    pretrain_collate_fn,
    get_sft_collate_fn,
    get_dpo_collate_fn,
    fill_loss_mask
)

# Re-export everything for convenience
__all__ = [
    # Core
    'Trainer',
    'SFTTrainer',
    'DPOTrainer',
    'GRPOTrainer',
    'train_configs',
    'TrainConfigBase',
    'TrainConfig',
    'SFTTrainConfig',
    'DPOTrainConfig',
    'GRPOTrainConfig',
    'DPOConfig',
    'GRPOConfig',

    # Optimization
    'create_optimizer',
    'OptimizerFactory',
    'create_lr_scheduler',
    'LRScheduler',
    'NoneLRScheduler',
    'WarmupCosineAnnealingLRScheduler',
    'LinearWarmupLinearDecayLRScheduler',
    'InverseSquareRootDecayLRScheduler',

    # Distributed
    'Parallel',
    'DsParallel',
    'save_checkpoint',
    'load_checkpoint',
    'load_checkpoint_for_eval',
    'save_best_checkpoint',
    'save_ds_checkpoint',
    'load_ds_checkpoint',
    'load_ds_checkpoint_for_eval',
    'save_steps',
    'load_steps',

    # Infrastructure
    'TrainerTools',
    'TokenizerManager',
    'log',
    'get_log_dir',
    'TrainArgsConverter',

    # Optimizers
    'SophiaG',
    'Lion',

    # Utils
    'get_trainable_params',
    'autocast',
    'pretrain_collate_fn',
    'get_sft_collate_fn',
    'get_dpo_collate_fn',
    'fill_loss_mask',

    # Evaluation
    'streaming_generate',
    'generate'
]