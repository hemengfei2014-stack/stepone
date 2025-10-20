import torch

from ...infrastructure.log import (
    log,
    get_log_dir
)
from ..scheduler_factory import LRScheduler


class WarmupStableDecayLRScheduler(LRScheduler):
    """
    WSD（Warmup-Stable-Decay）学习率调度器：
    - 阶段1（线性预热）：从 `initial_lr` 线性升至 `max_lr`，持续 `warmup_iters` 步。
    - 阶段2（平台期）：保持 `max_lr` 不变，直到进入末段衰减。
    - 阶段3（线性衰减）：在最后 `decay_portion * total_training_steps` 步线性衰减到 0。

    参考：SmolLM3 使用 WSD，warmup=2000，最后 10% 线性衰减到 0。

    参数：
    - optimizer: 目标优化器；本调度器通过写 optimizer.param_groups[i]['lr'] 设置学习率。
    - warmup_iters: 预热步数。
    - initial_lr: 初始学习率。
    - max_lr: 预热结束时的最大学习率（平台期与衰减起点）。
    - total_training_steps: 总训练步数（用于计算平台结束与衰减时长）。
    - decay_portion: 末段线性衰减占总步数的比例（默认 0.1）。
    - need_log: 是否记录每步学习率到 `logs/.../lr.txt`。
    """

    def __init__(
            self,
            *,
            optimizer: torch.optim.Optimizer,
            warmup_iters: int,
            initial_lr: float,
            max_lr: float,
            total_training_steps: int,
            decay_portion: float = 0.1,
            need_log: bool = False
    ):
        self._optimizer = optimizer
        self._initial_lr = initial_lr
        self._max_lr = max_lr
        self._warmup_iters = int(max(warmup_iters or 0, 0))
        self._total_training_steps = int(max(total_training_steps or 0, 0))

        # 规范化 decay_portion 到 [0, 1]
        self._decay_portion = float(decay_portion)
        if self._decay_portion < 0.0:
            self._decay_portion = 0.0
        if self._decay_portion > 1.0:
            self._decay_portion = 1.0

        # 步数与当前 lr 快照
        self._steps = -1
        self._current_lr = initial_lr

        # 预热期每步增量
        if self._warmup_iters > 0:
            self._warmup_lr_increment = (max_lr - initial_lr) / self._warmup_iters
        else:
            self._warmup_lr_increment = 0.0

        # 平台结束步（进入衰减的起点）：确保不早于 warmup 结束
        # 若 decay_portion=0，则 stable 到训练结束，无衰减；若=1，则 warmup 结束后立即衰减。
        stable_until = int(round((1.0 - self._decay_portion) * self._total_training_steps))
        self._stable_end_step = max(self._warmup_iters, stable_until)
        # 末段衰减步数（至少为1，避免除零）
        self._decay_total_steps = max(self._total_training_steps - self._stable_end_step, 1)

        self.need_log = need_log

    @property
    def cur_steps(self):
        return self._steps

    @property
    def cur_lr(self):
        return self._current_lr

    def step(self):
        self._steps += 1
        self._update_lr()

    def can_clip_grad(self):
        """
        预热阶段不裁剪；预热结束后允许裁剪。
        """
        return self._steps > self._warmup_iters

    def _update_lr(self):
        # 训练尚未开始或没有总步数的情况
        if self._total_training_steps <= 0:
            lr = self._initial_lr
        elif self._steps <= self._warmup_iters and self._warmup_iters > 0:
            # 线性预热
            lr = self._initial_lr + self._steps * self._warmup_lr_increment
        elif self._steps < self._stable_end_step:
            # 平台期：保持 max_lr
            lr = self._max_lr
        elif self._steps < self._total_training_steps:
            # 末段线性衰减到 0
            steps_since_stable = self._steps - self._stable_end_step
            decay_steps_remaining = max(self._decay_total_steps - steps_since_stable, 0)
            lr = self._max_lr * decay_steps_remaining / self._decay_total_steps
        else:
            # 训练结束后 lr=0
            lr = 0.0

        for param_group in self._optimizer.param_groups:
            param_group['lr'] = lr

        self._current_lr = lr

        if self.need_log:
            try:
                log(f"step={self.cur_steps},lr={lr}\n", f'{get_log_dir()}lr.txt')
            except Exception:
                pass

    def get_ckpt_dict(self) -> dict:
        return {
            'cur_lr': self._current_lr,
            'lr_steps': self.cur_steps,
        }

    def restore_ckpt_dict(self, ckpt: dict):
        if ckpt.get('cur_lr') is not None:
            self._current_lr = ckpt['cur_lr']

        if ckpt.get('lr_steps') is not None:
            self._steps = ckpt['lr_steps']

        self._update_lr()