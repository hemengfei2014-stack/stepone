from ..scheduler_factory import LRScheduler


class NoneLRScheduler(LRScheduler):
    """
    常数学习率调度器：不随步数变化，仅用于禁用调度器但保持一致的接口。
    """
    def __init__(self, initial_lr: float):
        # 当前 lr 快照（直接由外部配置给定）
        self._current_lr = initial_lr

    @property
    def cur_steps(self):
        """恒为 -1，表示未进行实际调度。"""
        return -1

    @property
    def cur_lr(self):
        """返回当前固定学习率。"""
        return self._current_lr

    def step(self): ...

    def can_clip_grad(self):
        """禁用调度器时也允许梯度裁剪。"""
        return True

    def get_ckpt_dict(self) -> dict:
        return {'cur_lr': self._current_lr}

    def restore_ckpt_dict(self, ckpt: dict):
        if ckpt['cur_lr']:
            self._current_lr = ckpt['cur_lr']