"""
Optimization module.

This module contains optimization components including optimizers,
learning rate schedulers, and optimization factories.
"""

from .optimizer_factory import OptimizerFactory

# Create convenience functions that delegate to the class methods
def create_optimizer(*args, **kwargs):
    """Convenience function for OptimizerFactory.create_optimizer"""
    return OptimizerFactory.create_optimizer(*args, **kwargs)
from .scheduler_factory import create_lr_scheduler, LRScheduler

# Re-export scheduler classes for convenience
from .schedulers import (
    NoneLRScheduler,
    WarmupCosineAnnealingLRScheduler,
    LinearWarmupLinearDecayLRScheduler,
    InverseSquareRootDecayLRScheduler,
    WarmupStableDecayLRScheduler
)

__all__ = [
    'create_optimizer',
    'OptimizerFactory',
    'create_lr_scheduler',
    'LRScheduler',
    'NoneLRScheduler',
    'WarmupCosineAnnealingLRScheduler',
    'LinearWarmupLinearDecayLRScheduler',
    'InverseSquareRootDecayLRScheduler',
    'WarmupStableDecayLRScheduler'
]