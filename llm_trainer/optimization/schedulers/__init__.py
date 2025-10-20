"""LR 调度器实现包（schedulers）。

在此目录下放置所有具体的 LR 调度器实现文件，
例如 `linear_warmup_cosine_decay_sgdr.py`、`linear_warmup_linear_decay.py`、
`inverse_square_root_decay.py`、`none.py` 等。

支持的调度器类型：
- 'none' / 'constant': 常数学习率调度器
- 'warmup_cosine' / 'linear_warmup_cosine_decay_sgdr': 线性预热 + 余弦衰减 + SGDR
- 'linear_decay' / 'linear_warmup_linear_decay': 线性预热 + 线性衰减
- 'inverse_sqrt' / 'inverse_square_root_decay': 线性预热 + 逆平方根衰减

新增调度器时：
- 新建对应模块并实现从 `llm_trainer.scheduler_factory.LRScheduler` 继承的类；
- 在配置中通过 `optim_config.lr_scheduler_type` 指定模块类型；
- 在 `scheduler_factory.py` 的 `_import_scheduler_class()` 中添加类型映射；
- 在 `scheduler_factory.py` 的 `create_lr_scheduler()` 中添加参数处理逻辑。
"""

from .none import NoneLRScheduler
from .linear_warmup_cosine_decay_sgdr import WarmupCosineAnnealingLRScheduler
from .linear_warmup_linear_decay import LinearWarmupLinearDecayLRScheduler
from .inverse_square_root_decay import InverseSquareRootDecayLRScheduler
from .warmup_stable_linear_decay import WarmupStableDecayLRScheduler

__all__ = [
    'NoneLRScheduler',
    'WarmupCosineAnnealingLRScheduler',
    'LinearWarmupLinearDecayLRScheduler',
    'InverseSquareRootDecayLRScheduler',
    'WarmupStableDecayLRScheduler'
]