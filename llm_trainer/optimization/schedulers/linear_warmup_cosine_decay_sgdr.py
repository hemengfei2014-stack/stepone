import math
import torch

from ...infrastructure.log import (
    log,
    get_log_dir
)
from ..scheduler_factory import LRScheduler


class WarmupCosineAnnealingLRScheduler(LRScheduler):
    """
    线性 Warmup + 余弦退火（可选 SGDR 周期复用）学习率调度器。

    参数：
    - optimizer: 目标优化器；本调度器通过写 optimizer.param_groups[i]['lr'] 设置学习率。
    - warmup_iters: 预热步数。示例：1000 表示前 1000 次 step 线性升至 max_lr。
    - initial_lr: 初始学习率。示例：1e-4。
    - min_lr: 余弦退火的下限。示例：5e-5。
    - max_lr: 预热结束时的上限（退火起点）。示例：3e-4。
    - cosine_annealing_period: 每个退火周期长度（步数）。示例：20000。
    - cosine_annealing_period_mul: 周期长度倍率（SGDR）。0 表示关闭复用，仅一个周期；
      >0 表示第 k 个周期长度为 period * (max(mul, 1) ** k)。
    - need_log: 是否记录每步学习率到 `logs/.../lr.txt`。
    """
    def __init__(
            self,
            *,
            optimizer: torch.optim.Optimizer,
            warmup_iters: int,
            initial_lr: float,
            min_lr: float,
            max_lr: float,
            cosine_annealing_period: int,  # 每个周期的步数
            cosine_annealing_period_mul: int = 0,  # 周期长度的倍数
            need_log: bool = False
    ):
        super().__init__()

        # 优化器句柄：用于设置每个参数组的 lr
        self._optimizer = optimizer
        # 初始 lr（第 0 步 _steps==0 时会以 initial_lr + 0 * increment 写回）
        self._initial_lr = initial_lr
        # 退火过程的下限 lr（当超过总退火步数或周期末尾时不再低于此值）
        self._min_lr = min_lr
        # 预热完成后的上限 lr（退火的起始基准）
        self._max_lr = max_lr
        # 预热步数：线性从 initial_lr 升至 max_lr
        # 示例：warmup_iters=1000, initial_lr=1e-4, max_lr=3e-4 ->
        # 每步增量 _lr_increment=(3e-4-1e-4)/1000=2e-7
        self._warmup_iters = warmup_iters

        # 余弦退火周期长度（单位：步）
        # 示例：cosine_annealing_period=20000 表示一个周期 2e4 步
        self._cosine_annealing_period = cosine_annealing_period
        # SGDR 周期倍率（>=1 有效；0 表示不复用，仅一个周期）
        # 示例：mul=2 -> 周期序列长度为 [T, 2T, 4T, ...]
        self._cosine_annealing_period_mul = cosine_annealing_period_mul

        # 当前周期内已走过的步数（进入退火阶段后开始累计，范围 [0, T_max)）
        self.T_cur = 0  # 当前周期内已走过的步数
        # 当前周期编号，从 0 开始；每当 T_cur==T_max 时自增并重置 T_cur
        self.cycle = 0  # 当前周期编号

        # 预热期每步 lr 增量；当 warmup_iters==0 时为 0（不预热）
        if warmup_iters != 0:
            self._lr_increment = (max_lr - initial_lr) / warmup_iters
        else:
            self._lr_increment = 0

        # 累计调度步数；初始化为 -1，使得第一次 step 后为 0（便于 warmup 的边界处理）
        self._steps = -1
        # 当前学习率快照；与 optimizer.param_groups 保持一致
        self._current_lr = initial_lr
        # 余弦退火的基准 lr（第一次进入退火分支时记录 cur_lr 作为基准）
        self._cosine_annealing_base_lr = None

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
        推进一个调度步，并据当前阶段（预热/退火/保持）更新 lr。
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
        - 步段 A（保持最小 lr）：当 period_mul==0 且 steps >= warmup_iters + period 时，lr 固定为 min_lr。
        - 步段 B（线性预热）：当 steps <= warmup_iters，lr 按 `initial_lr + steps * _lr_increment` 线性增长。
        - 步段 C（余弦退火）：当 steps > warmup_iters，按当前周期 T_max 与 T_cur 逐步退火：
          lr = min_lr + (base_lr - min_lr) * (1 + cos(pi * T_cur / T_max)) / 2

        示例：
        - 预热：warmup_iters=1000, initial_lr=1e-4, max_lr=3e-4 -> 第 500 步 lr=1e-4+500*2e-7=2e-4。
        - 单周期退火：period=20000, period_mul=0 -> 进入退火后，最多 2e4 步退至 min_lr，随后保持 min_lr。
        - SGDR：period=10000, period_mul=2 -> 周期长度序列为 [10000, 20000, 40000, ...]，每到周期末 `cycle+=1`。
        """
        # 如果 period_mul 是 0，则认为没有周期复用；超过余弦退火总步数后保持最小 lr
        if self._cosine_annealing_period_mul == 0 and self._steps >= self._cosine_annealing_period + self._warmup_iters:
            lr = self._min_lr
            for param_group in self._optimizer.param_groups:
                param_group['lr'] = lr
        elif self._steps <= self._warmup_iters:
            # 线性预热：从 initial_lr 增长到 max_lr
            lr = self._initial_lr + self._steps * self._lr_increment
            for param_group in self._optimizer.param_groups:
                param_group['lr'] = lr
        else:
            if not self._cosine_annealing_base_lr:
                # 第一次进入退火阶段时锁定基准 lr
                self._cosine_annealing_base_lr = self.cur_lr

            # 计算当前周期的最大步数 T_max
            T_max = self._cosine_annealing_period * (max(self._cosine_annealing_period_mul, 1) ** self.cycle)

            # 更新周期内步数，并在达到周期末尾时推进到下一个周期
            self.T_cur += 1
            if self.T_cur >= T_max:
                self.cycle += 1
                self.T_cur = 0  # 重置周期步数

            # 计算当前 lr（相对基准 lr 做退火）
            cos_factor = (1 + math.cos(math.pi * self.T_cur / T_max)) / 2
            lr = self._min_lr + (self._cosine_annealing_base_lr - self._min_lr) * cos_factor

            for param_group in self._optimizer.param_groups:
                param_group['lr'] = lr

        # 更新快照与日志
        self._current_lr = lr

        if self.need_log:
            log(f"step={self.cur_steps},lr={lr}\n", f'{get_log_dir()}lr.txt')

    def get_ckpt_dict(self) -> dict:
        """导出调度器状态，用于断点续训。"""
        return {
            'cur_lr': self._current_lr,
            'lr_steps': self.cur_steps,
            'cosine_annealing_base_lr': self._cosine_annealing_base_lr,
            't_cur': self.T_cur,
            'cycle': self.cycle,
        }

    def restore_ckpt_dict(self, ckpt: dict):
        """
        从检查点恢复状态，并立刻调用 _update_lr 将当前 lr 写回优化器。
        - 注意：若某些键不存在或为假值，保持现有状态。
        """
        if ckpt['cur_lr']:
            self._current_lr = ckpt['cur_lr']

        if ckpt['lr_steps']:
            self._steps = ckpt['lr_steps']

        if ckpt['cosine_annealing_base_lr']:
            self._cosine_annealing_base_lr = ckpt['cosine_annealing_base_lr']

        if ckpt['t_cur']:
            self.T_cur = ckpt['t_cur']

        if ckpt['cycle']:
            self.cycle = ckpt['cycle']

        self._update_lr()