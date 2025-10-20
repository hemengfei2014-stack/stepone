from abc import ABC, abstractmethod
import importlib
from typing import Optional
import torch


class LRScheduler(ABC):
    """
    学习率调度器抽象基类。
    - 约定：调度器的 step 与优化器的 step 调用时序由外部统一控制；
      在本工程中由 Trainer._step() 在每次优化器真实 step 前调用。
    - 语义：无论在优化器 step 前或后调用，本调度器都保证等价（内部自洽）。

    属性：
    - cur_steps: 当前调用 step() 的累计次数（调度步数）。
    - cur_lr: 当前学习率（反映最近一次 _update_lr 写入到 optimizer.param_groups 的值）。
    方法：
    - step(): 推进一个调度步，并更新学习率。
    - can_clip_grad(): 是否允许进行梯度裁剪（例如预热期间可选择禁用）。
    - get_ckpt_dict() / restore_ckpt_dict(): 导出/恢复调度器状态，便于断点续训。
    """
    @property
    @abstractmethod
    def cur_steps(self): ...

    @property
    @abstractmethod
    def cur_lr(self): ...

    @abstractmethod
    def step(self): ...

    @abstractmethod
    def can_clip_grad(self): ...

    @abstractmethod
    def get_ckpt_dict(self) -> dict: ...

    @abstractmethod
    def restore_ckpt_dict(self, ckpt: dict): ...


def _import_scheduler_class(type_name: str):
    """根据类型名动态导入调度器实现类。

    约定：
    - 'none' -> llm_trainer.schedulers.none.NoneLRScheduler
    - 'warmup_cosine' / 'warmup_cosine_annealing' / 'linear_warmup_cosine_decay_sgdr' ->
        llm_trainer.schedulers.linear_warmup_cosine_decay_sgdr.WarmupCosineAnnealingLRScheduler
    - 'linear_warmup_linear_decay' / 'linear_decay' ->
        llm_trainer.schedulers.linear_warmup_linear_decay.LinearWarmupLinearDecayLRScheduler
    - 'inverse_square_root_decay' / 'inverse_sqrt' ->
        llm_trainer.schedulers.inverse_square_root_decay.InverseSquareRootDecayLRScheduler
    """
    name = (type_name or '').lower()

    if name in ('none', 'constant'):
        module = importlib.import_module('llm_trainer.optimization.schedulers.none')
        return getattr(module, 'NoneLRScheduler')
    elif name in ('warmup_cosine', 'warmup_cosine_annealing', 'linear_warmup_cosine_decay_sgdr'):
        module = importlib.import_module('llm_trainer.optimization.schedulers.linear_warmup_cosine_decay_sgdr')
        return getattr(module, 'WarmupCosineAnnealingLRScheduler')
    elif name in ('linear_warmup_linear_decay', 'linear_decay'):
        module = importlib.import_module('llm_trainer.optimization.schedulers.linear_warmup_linear_decay')
        return getattr(module, 'LinearWarmupLinearDecayLRScheduler')
    elif name in ('inverse_square_root_decay', 'inverse_sqrt'):
        module = importlib.import_module('llm_trainer.optimization.schedulers.inverse_square_root_decay')
        return getattr(module, 'InverseSquareRootDecayLRScheduler')
    elif name in ('warmup_stable_linear_decay', 'warmup_stable_decay', 'wsd'):
        module = importlib.import_module('llm_trainer.optimization.schedulers.warmup_stable_linear_decay')
        return getattr(module, 'WarmupStableDecayLRScheduler')
    else:
        raise ValueError(f'未知的 lr 调度器类型: {type_name}')


def create_lr_scheduler(
        *,
        optimizer: torch.optim.Optimizer,
        initial_lr: float,
        optim_config,
        need_log: bool = False
) -> LRScheduler:
    """
    工厂方法：根据 `optim_config.lr_scheduler_type` 创建调度器。

    行为：
    - 若 `enable_lr_scheduler` 为 False 或类型为 'none'，返回常数调度器。
    - 若类型为 'warmup_cosine'，返回 Warmup+Cosine 退火调度器。
    - 若类型为 'linear_decay'，返回 Linear Warmup + Linear Decay 调度器。
    - 若类型为 'inverse_sqrt'，返回 Linear Warmup + Inverse Square Root Decay 调度器。
    - 未来新增的类型，可通过在 `llm_trainer/schedulers/` 新增模块并命名后直接使用。
    """
    # 若未启用调度器，直接返回常数调度器
    if not getattr(optim_config, 'enable_lr_scheduler', False):
        cls = _import_scheduler_class('none')
        return cls(initial_lr)

    # 根据配置选择调度器类型（默认 warmup_cosine）
    type_name: Optional[str] = getattr(optim_config, 'lr_scheduler_type', None) or 'warmup_cosine'
    cls = _import_scheduler_class(type_name)

    # 常数调度器特殊处理
    if cls.__name__ == 'NoneLRScheduler':
        return cls(initial_lr)

    # 通用参数
    warmup_iters = getattr(optim_config, 'warmup_iters', 0) or 0
    max_lr = getattr(optim_config, 'max_lr', None) or initial_lr

    # 根据调度器类型选择不同的参数
    scheduler_name = cls.__name__

    if scheduler_name == 'WarmupCosineAnnealingLRScheduler':
        # Cosine Annealing 调度器参数
        min_lr = getattr(optim_config, 'min_lr', None) or initial_lr
        cosine_annealing_period = getattr(optim_config, 'cosine_annealing_period', None) or 0
        cosine_annealing_period_mul = getattr(optim_config, 'cosine_annealing_period_mul', 0) or 0

        return cls(
            optimizer=optimizer,
            warmup_iters=warmup_iters,
            initial_lr=initial_lr,
            min_lr=min_lr,
            max_lr=max_lr,
            cosine_annealing_period=cosine_annealing_period,
            cosine_annealing_period_mul=cosine_annealing_period_mul,
            need_log=need_log
        )

    elif scheduler_name == 'LinearWarmupLinearDecayLRScheduler':
        # Linear Decay 调度器参数
        total_training_steps = getattr(optim_config, 'total_training_steps', None)
        if total_training_steps is None:
            raise ValueError("LinearWarmupLinearDecayLRScheduler requires 'total_training_steps' parameter")

        return cls(
            optimizer=optimizer,
            warmup_iters=warmup_iters,
            initial_lr=initial_lr,
            max_lr=max_lr,
            total_training_steps=total_training_steps,
            need_log=need_log
        )

    elif scheduler_name == 'InverseSquareRootDecayLRScheduler':
        # Inverse Square Root Decay 调度器参数
        return cls(
            optimizer=optimizer,
            warmup_iters=warmup_iters,
            initial_lr=initial_lr,
            max_lr=max_lr,
            need_log=need_log
        )

    elif scheduler_name == 'WarmupStableDecayLRScheduler':
        # Warmup-Stable-Decay 调度器参数
        total_training_steps = getattr(optim_config, 'total_training_steps', None)
        if total_training_steps is None:
            raise ValueError("WarmupStableDecayLRScheduler requires 'total_training_steps' parameter")

        decay_portion = getattr(optim_config, 'wsd_decay_portion', 0.1) or 0.1

        return cls(
            optimizer=optimizer,
            warmup_iters=warmup_iters,
            initial_lr=initial_lr,
            max_lr=max_lr,
            total_training_steps=total_training_steps,
            decay_portion=float(decay_portion),
            need_log=need_log
        )

    else:
        raise ValueError(f"未知调度器类: {scheduler_name}")