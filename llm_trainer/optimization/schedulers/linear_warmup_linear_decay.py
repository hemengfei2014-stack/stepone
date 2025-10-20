import torch

from ..scheduler_factory import LRScheduler


class LinearWarmupLinearDecayLRScheduler(LRScheduler):
    """
    线性 Warmup + 线性衰减学习率调度器。

    这是现代LLM训练中最常用的调度器之一，被LLaMA、PaLM等成功模型采用。

    参数：
    - optimizer: 目标优化器；本调度器通过写 optimizer.param_groups[i]['lr'] 设置学习率。
    - warmup_iters: 预热步数。示例：1000 表示前 1000 次 step 线性升至 max_lr。
    - initial_lr: 初始学习率。示例：1e-4。
    - max_lr: 预热结束时的最大学习率。示例：3e-4。
    - total_training_steps: 总训练步数。用于计算线性衰减的终点。
    - need_log: 是否记录每步学习率到 `logs/.../lr.txt`。

    学习率变化规律：
    - 阶段1（线性预热）: steps ∈ [0, warmup_iters]
      lr = initial_lr + (max_lr - initial_lr) * (steps / warmup_iters)

    - 阶段2（线性衰减）: steps ∈ [warmup_iters, total_training_steps]
      lr = max_lr * (total_training_steps - steps) / (total_training_steps - warmup_iters)
      当 steps = total_training_steps 时，lr = 0
    """
    def __init__(
            self,
            *,
            optimizer: torch.optim.Optimizer,
            warmup_iters: int,
            initial_lr: float,
            max_lr: float,
            total_training_steps: int,
            need_log: bool = False
    ):
        # 优化器句柄：用于设置每个参数组的 lr
        self._optimizer = optimizer
        # 初始 lr（预热起点）
        self._initial_lr = initial_lr
        # 最大 lr（预热终点，衰减起点）
        self._max_lr = max_lr
        # 预热步数
        self._warmup_iters = warmup_iters
        # 总训练步数（衰减终点）
        self._total_training_steps = total_training_steps

        # 累计调度步数；初始化为 -1，使得第一次 step 后为 0
        self._steps = -1
        # 当前学习率快照；与 optimizer.param_groups 保持一致
        self._current_lr = initial_lr

        # 预热期的学习率增量
        if warmup_iters > 0:
            self._warmup_lr_increment = (max_lr - initial_lr) / warmup_iters
        else:
            self._warmup_lr_increment = 0.0

        # 衰减期的学习率减量（每步减少量）
        decay_steps = max(total_training_steps - warmup_iters, 1)  # 避免除零
        self._decay_lr_decrement = max_lr / decay_steps

        # 是否写 lr 日志
        self.need_log = need_log

    @property
    def cur_steps(self):
        """返回当前的调度步数（调用 step() 的累计次数）。"""
        return self._steps

    @property
    def cur_lr(self):
        """返回当前学习率（最近一次 _update_lr 写回值）。"""
        return self._current_lr

    def step(self):
        """
        推进一个调度步，并据当前阶段（预热/衰减）更新 lr。
        - 约定：Trainer 在每次真实优化器 step 前调用此方法（保持时序一致）。
        """
        self._steps += 1
        self._update_lr()

    def can_clip_grad(self):
        """
        是否允许进行梯度裁剪。
        - 设计：预热阶段（steps <= warmup_iters）一般不裁剪，避免扰动早期梯度；
          当 steps > warmup_iters 时返回 True。
        """
        return self._steps > self._warmup_iters

    def _update_lr(self):
        """
        根据当前步数更新学习率：
        - 阶段1（线性预热）：当 steps <= warmup_iters，lr 从 initial_lr 线性增长到 max_lr。
        - 阶段2（线性衰减）：当 steps > warmup_iters，lr 从 max_lr 线性衰减到 0。

        边界情况处理：
        - 如果 total_training_steps <= warmup_iters，则只有预热阶段，无衰减
        - 如果 steps 超过 total_training_steps，lr 保持为 0
        """
        if self._steps <= self._warmup_iters and self._warmup_iters > 0:
            # 线性预热阶段
            lr = self._initial_lr + self._steps * self._warmup_lr_increment
        elif self._steps < self._total_training_steps:
            # 线性衰减阶段
            steps_since_warmup = self._steps - self._warmup_iters
            decay_steps_remaining = max(self._total_training_steps - self._warmup_iters - steps_since_warmup, 0)
            lr = self._max_lr * decay_steps_remaining / max(self._total_training_steps - self._warmup_iters, 1)
        else:
            # 训练结束后的阶段，学习率为0
            lr = 0.0

        # 更新优化器的学习率
        for param_group in self._optimizer.param_groups:
            param_group['lr'] = lr

        # 更新快照
        self._current_lr = lr

    def get_ckpt_dict(self) -> dict:
        """导出调度器状态，用于断点续训。"""
        return {
            'cur_lr': self._current_lr,
            'lr_steps': self.cur_steps,
        }

    def restore_ckpt_dict(self, ckpt: dict):
        """
        从检查点恢复状态，并立刻调用 _update_lr 将当前 lr 写回优化器。
        - 注意：若某些键不存在或为假值，保持现有状态。
        """
        if ckpt.get('cur_lr') is not None:
            self._current_lr = ckpt['cur_lr']

        if ckpt.get('lr_steps') is not None:
            self._steps = ckpt['lr_steps']

        self._update_lr()