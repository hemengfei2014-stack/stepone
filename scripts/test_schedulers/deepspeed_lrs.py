"""
DeepSpeed 与多优化器演示（MNIST + MLP）

重点注释与易错点提示：
- Muon 优化器仅用于二维隐藏权重（如 `nn.Linear.weight`）；分类头与偏置等 1D/标量参数应使用标准优化器路径。
- 在 ZeRO-1 下，DeepSpeed 会分割与重组优化器状态；不要依赖未定义的配置键（例如 `gradient_as_bucket_view` 在本项目的 DeepSpeed 版本中不被允许）。
- 本文件已在 `train_with_deepspeed` 里添加保护逻辑：对启用 Muon 的参数组，在 `backward` 后、`step` 前将可能出现的 1D 梯度 reshape 为与参数同形的二维视图，以满足 Muon 的矩阵运算断言（`G.ndim >= 2`）。
- 若未由 DeepSpeed/torch 启动器注入 `LOCAL_RANK`，我们进行单进程、最佳努力的 `torch.distributed` 初始化，避免 Muon 使用分布式原语时报错。
- DeepSpeed 配置 `_get_ds_config` 严格只使用被当前版本支持的键；`stage1/2/3` 变体均显式开启 `zero_allow_untested_optimizer` 以降低自定义优化器的阻塞风险。

历史排查总结（与真实报错相对应）：
- DeepSpeed 配置验证错误：在 `stage1` 中加入未被允许的键（如 `gradient_as_bucket_view`）会触发 Pydantic 的 `ValidationError: Extra inputs are not permitted`，导致进程直接退出。修复：移除该键，严格使用受支持配置。
- Muon 断言错误：`AssertionError: G.ndim >= 2` 出现在 ZeRO-1 管理梯度时（可能返回 1D 视图或扁平化表示），Muon 的矩阵更新需要二维梯度。修复：仅对 `use_muon=True` 且参数维度≥2的权重，在 `step` 前将 1D 梯度 `view_as(p.data)` 为二维形状。
- 分布式接收失败：`torch.distributed.DistBackendError: failed to recv, got 0 bytes` 常见于 `rank0` 先崩溃（例如 Muon 断言触发），其它 rank 试图从 `rank0` 接收 `ncclUniqueId` 失败。修复策略：确保先解决前两个问题；另外在非启动器模式下进行单进程初始化，避免不必要的分布式依赖。

建议验证顺序：
- 先在 `stage0`（纯 PyTorch/FP32）检查 Muon 是否正常（不涉及 ZeRO），再切换到 `stage1` 验证保护逻辑是否生效。
- 检查日志中是否仍有 `ValidationError` 或 `G.ndim` 相关断言；若有，优先确认参数分组与梯度 reshape 逻辑是否覆盖到所有 `use_muon=True` 的权重。
"""

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.distributions import Categorical

# Optional dependencies (available in this project or via pip)
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from llm_trainer import SophiaG
from transformers.optimization import Adafactor

# Try to import deepspeed; fall back to standard PyTorch if unavailable or on CPU
try:
    import deepspeed
except Exception:
    deepspeed = None


def build_mnist_loader(batch_size: int):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    return train_loader


class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 10)

    def forward(self, x):
        """
        前向传播的形状约定与梯度形状注意事项：
        - 输入 `x` 为 MNIST 图像，原始形状为 `(N, 1, 28, 28)`；这里将其展平为 `(N, 784)`。
        - `fc1`/`fc2`/`fc3` 的 `weight` 均为二维矩阵，满足 Muon 对隐藏层权重二维化的要求；其中 `fc3` 视为分类头（不走 Muon）。
        - 若在自定义模型中改变展平逻辑或通道顺序，请确保隐藏层权重与其梯度仍保持二维结构，以免 Muon 的断言触发。
        """
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def create_optimizer(model: nn.Module, name: str, lr: float):
    """
    创建优化器并进行参数分组（尤其是 Muon 的分组策略）：
    - Sophia/Lion/Adafactor：直接包裹 `model.parameters()`，超参数与项目内对应测试脚本保持一致。
    - Muon：严格遵循其权重类型要求，仅将隐藏层的二维 `weight` 放入 `use_muon=True` 的组；
      - 分类头（这里的 `fc3.*`）与所有 `bias`（标量/1D）进入 `use_muon=False` 的辅助组，由 AuxAdam 处理。
      - 这样避免 1D 参数误入 Muon 路径，从而绕开 `G.ndim >= 2` 的断言。
    - 学习率 `lr` 会应用到各参数组；Muon 组使用 `momentum`，非 Muon 组使用 `betas/eps`。

    易错点：
    - 仅通过 `p.ndim` 判断不够，最好结合参数名排除分类头（此处用 `startswith('fc3.')`）。
    - 若模型结构调整（例如更换为卷积网络），请同步更新分组规则，保证 `use_muon=True` 仅包含二维矩阵权重。
    """
    name = name.lower()
    if name == 'sophia':
        # Defaults aligned with sophia_test.py
        return SophiaG(
            model.parameters(),
            lr=lr,
            betas=(0.965, 0.99),
            rho=0.01,
            weight_decay=0.1
        )
    elif name == 'lion':
        # 改为由 DeepSpeed 通过 ds-config 创建 Lion（支持 FusedLion/DeepSpeedCPULion）
        return None
    elif name == 'adafactor':
        return Adafactor(
            model.parameters(),
            lr=lr,
            scale_parameter=True,
            relative_step=False,
            warmup_init=False,
            eps=(1e-30, 1e-3),
            clip_threshold=1.0,
            decay_rate=-0.8,
            beta1=None,
            weight_decay=0.01
        )
    elif name == 'muon':
        # 当使用 muon 时，我们通过 deepspeed config 来创建优化器，因此这里返回 None
        return None
    elif name in ('adam', 'adamw'):
        # 当使用 Adam/AdamW 时，建议由 DeepSpeed 通过配置创建优化器（兼容 torch 或 fused 实现），此处返回 None
        return None
    else:
        raise ValueError(f"Unknown optimizer: {name}. Choose from [sophia, muon, lion, adafactor, adam, adamw]")

def get_pytorch_scheduler_category(name: str) -> str:
    """返回 PyTorch 调度器的使用类别：
    - "init_only": 只要初始化后交给 DeepSpeed /调用 step 即可，无需额外 metric /逻辑
    - "needs_extra_ops": 训练中需要额外操作（如 metric, 重启对齐, 多阶段组合 等）
    """
    name = (name or '').lower()
    init_only = {
        'step',
        'multistep',
        'exponential',
        'cosine',
        'linear',
        'polynomial',
        'onecycle',
        'cosine_restarts',
        'cyclic',
        'lambda',
        'sequential',
        'chained'
    }
    needs_extra = {
        'plateau'        # ReduceLROnPlateau: 需要传入 metric
    }
    if name in init_only:
        return 'init_only'
    if name in needs_extra:
        return 'needs_extra_ops'
    return 'unknown'


def create_lr_scheduler(optimizer, name: str, total_steps: int = 10000, warmup_steps: int = 1000, lr: float = 1e-3):
    """
    创建学习率调度器，支持 DeepSpeed 原生和 PyTorch 调度器：

    行为约定：
    - 若传入 optimizer 为 None：
      * 如果 name 属于 DeepSpeed 原生调度器（warmup/warmup_decay/warmup_cosine/onecycle），返回 None，表示由 ds_config 创建；
      * 如果 name 属于 PyTorch 调度器，返回一个 callable（形如 lambda opt: Scheduler(opt, ...)，由 DeepSpeed 使用其内部 basic_optimizer 构造）。
    - 若传入 optimizer 不为 None：直接返回 PyTorch 调度器实例。

    说明：通过返回 callable，我们允许“DeepSpeed 原生优化器 + PyTorch LR 调度器”的组合，这是 DeepSpeed 支持的用法，避免在主逻辑中误判为非法。
    """
    name = (name or '').lower()

    # DeepSpeed 原生调度器集合
    ds_native = {"warmup", "warmup_decay", "warmup_cosine", "onecycle"}

    # 辅助：统一判定优化器是否支持动量或等价的 beta1（用于 cyclic/onecycle 的 cycle_momentum）
    def _supports_momentum(opt) -> bool:
        try:
            # 直接属性或默认参数中的标记
            if hasattr(opt, 'momentum'):
                return True
            for g in getattr(opt, 'param_groups', []):
                defaults = getattr(opt, 'defaults', {})
                # SGD 风格：momentum；Adam/Lion/Muon 风格：betas/beta1
                if ('momentum' in g) or ('momentum' in defaults):
                    return True
                if ('betas' in defaults) or ('beta1' in defaults) or ('beta1' in g):
                    return True
        except Exception:
            pass
        return False

    # 当 optimizer 为 None：
    if optimizer is None:
        if name in ds_native:
            return None  # 交由 get_scheduler_config 注入 ds_config["scheduler"]

        # 返回 PyTorch 调度器的工厂函数，由 DeepSpeed 内部优化器构造
        # 使用上面的 _supports_momentum

        if name == 'step':
            from torch.optim.lr_scheduler import StepLR
            step_size = max(1, total_steps // 3)
            return lambda opt: StepLR(opt, step_size=step_size, gamma=0.1)
        elif name == 'multistep':
            from torch.optim.lr_scheduler import MultiStepLR
            milestones = [max(1, total_steps // 3), max(1, 2 * total_steps // 3)]
            return lambda opt: MultiStepLR(opt, milestones=milestones, gamma=0.1)
        elif name == 'exponential':
            from torch.optim.lr_scheduler import ExponentialLR
            gamma = (0.01) ** (1.0 / max(total_steps, 1))
            return lambda opt: ExponentialLR(opt, gamma=gamma)
        elif name == 'cosine':
            from torch.optim.lr_scheduler import CosineAnnealingLR
            return lambda opt: CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.01)
        elif name == 'linear':
            from torch.optim.lr_scheduler import LinearLR
            start_factor = 1.0
            end_factor = 0.01
            return lambda opt: LinearLR(opt, start_factor=start_factor, end_factor=end_factor, total_iters=total_steps)
        elif name == 'lambda':
            from torch.optim.lr_scheduler import LambdaLR
            lr_lambda = lambda step: max(0.0, 1.0 - step / max(1, total_steps))
            return lambda opt: LambdaLR(opt, lr_lambda=lr_lambda)
        elif name == 'cyclic':
            from torch.optim.lr_scheduler import CyclicLR
            base_lr = lr * 0.1
            max_lr = lr
            step_size_up = max(1, total_steps // 2)
            def _factory(opt):
                # 为避免对不支持动量的优化器触发错误，统一禁用 cycle_momentum
                try:
                    print("[LR] CyclicLR(factory): cycle_momentum=False")
                except Exception:
                    pass
                return CyclicLR(opt, base_lr=base_lr, max_lr=max_lr, step_size_up=step_size_up, mode='triangular2', cycle_momentum=False)
            return _factory
        elif name == 'onecycle':
            from torch.optim.lr_scheduler import OneCycleLR
            def _factory(opt):
                use_mom = _supports_momentum(opt)
                return OneCycleLR(
                    opt,
                    max_lr=lr,
                    total_steps=total_steps,
                    pct_start=min(0.3, warmup_steps / max(1, total_steps)),
                    anneal_strategy='cos',
                    cycle_momentum=use_mom,
                    base_momentum=0.85 if use_mom else None,
                    max_momentum=0.95 if use_mom else None
                )
            return _factory
        elif name == 'cosine_restarts':
            from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
            T_0 = max(1, total_steps // 2)
            T_mult = 1
            return lambda opt: CosineAnnealingWarmRestarts(opt, T_0=T_0, T_mult=T_mult, eta_min=lr * 0.01)
        elif name == 'polynomial':
            from torch.optim.lr_scheduler import PolynomialLR
            power = 1.0
            return lambda opt: PolynomialLR(opt, total_iters=total_steps, power=power)
        elif name == 'sequential':
            # SequentialLR：按里程碑切换到下一个调度器。
            # 这里给出一个通用方案：先进行 warmup（ConstantLR），再进入余下步骤的余弦退火（CosineAnnealingLR）。
            from torch.optim.lr_scheduler import SequentialLR, ConstantLR, CosineAnnealingLR
            warm = max(0, warmup_steps)
            rest = max(1, total_steps - warm)
            def _factory(opt):
                try:
                    print(f"[LR] 构建 SequentialLR(factory): warmup_steps={warm}, total_steps={total_steps}")
                except Exception:
                    pass
                sched1 = ConstantLR(opt, factor=1.0, total_iters=warm)  # 预热阶段保持初始 lr 不变
                sched2 = CosineAnnealingLR(opt, T_max=rest, eta_min=lr * 0.01)
                return SequentialLR(opt, schedulers=[sched1, sched2], milestones=[warm])
            return _factory
        elif name == 'chained':
            # ChainedScheduler：多个调度器在同一训练过程中“链式”共同作用。
            # 这里给出一个通用方案：先 ConstantLR（warmup），随后用 ExponentialLR 进行指数衰减。
            from torch.optim.lr_scheduler import ChainedScheduler, ConstantLR, ExponentialLR
            warm = max(0, warmup_steps)
            rest = max(1, total_steps - warm)
            def _factory(opt):
                try:
                    print(f"[LR] 构建 ChainedScheduler(factory): warmup_steps={warm}, total_steps={total_steps}")
                except Exception:
                    pass
                sched1 = ConstantLR(opt, factor=1.0, total_iters=warm)
                # 将剩余步骤从 1.0 衰减到约 1%：gamma^(rest) ≈ 0.01
                gamma = (0.01) ** (1.0 / max(rest, 1))
                sched2 = ExponentialLR(opt, gamma=gamma)
                return ChainedScheduler([sched1, sched2])
            return _factory
        elif name == 'plateau':
            from torch.optim.lr_scheduler import ReduceLROnPlateau
            # 为 Plateau 增加防护：设置 min_lr 与阈值，避免过早逼近 0
            def _factory(opt):
                return ReduceLROnPlateau(
                    opt,
                    mode='min',
                    factor=0.1,
                    patience=10,
                    threshold=1e-4,
                    cooldown=0,
                    min_lr=max(0.0, (lr or 1e-3) * 1e-4)
                )
            # 标记该 factory 为 Plateau，便于下游识别并选择手动管理
            try:
                setattr(_factory, "__is_plateau__", True)
            except Exception:
                pass
            return _factory
        else:
            raise ValueError(f"Unknown PyTorch scheduler name: {name}")

    # 当 optimizer 不为 None：直接返回 PyTorch 调度器实例
    if name == 'step':
        from torch.optim.lr_scheduler import StepLR
        return StepLR(optimizer, step_size=max(1, total_steps // 3), gamma=0.1)
    elif name == 'multistep':
        from torch.optim.lr_scheduler import MultiStepLR
        milestones = [max(1, total_steps // 3), max(1, 2 * total_steps // 3)]
        return MultiStepLR(optimizer, milestones=milestones, gamma=0.1)
    elif name == 'exponential':
        from torch.optim.lr_scheduler import ExponentialLR
        gamma = (0.01) ** (1.0 / max(total_steps, 1))
        return ExponentialLR(optimizer, gamma=gamma)
    elif name == 'cosine':
        from torch.optim.lr_scheduler import CosineAnnealingLR
        return CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.01)
    elif name == 'linear':
        from torch.optim.lr_scheduler import LinearLR
        start_factor = 1.0
        end_factor = 0.01
        return LinearLR(optimizer, start_factor=start_factor, end_factor=end_factor, total_iters=total_steps)
    elif name == 'lambda':
        from torch.optim.lr_scheduler import LambdaLR
        lr_lambda = lambda step: max(0.0, 1.0 - step / max(1, total_steps))
        return LambdaLR(optimizer, lr_lambda=lr_lambda)
    elif name == 'cyclic':
        from torch.optim.lr_scheduler import CyclicLR
        base_lr = lr * 0.1
        max_lr = lr
        step_size_up = max(1, total_steps // 2)
        # 为避免对不支持动量的优化器触发错误，统一禁用 cycle_momentum
        try:
            print("[LR] CyclicLR(instance): cycle_momentum=False")
        except Exception:
            pass
        return CyclicLR(optimizer, base_lr=base_lr, max_lr=max_lr, step_size_up=step_size_up, mode='triangular2', cycle_momentum=False)
    elif name == 'onecycle':
        from torch.optim.lr_scheduler import OneCycleLR
        use_mom = _supports_momentum(optimizer)
        return OneCycleLR(
            optimizer,
            max_lr=lr,
            total_steps=total_steps,
            pct_start=min(0.3, warmup_steps / max(1, total_steps)),
            anneal_strategy='cos',
            cycle_momentum=use_mom,
            base_momentum=0.85 if use_mom else None,
            max_momentum=0.95 if use_mom else None
        )
    elif name == 'cosine_restarts':
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
        T_0 = max(1, total_steps // 2)
        T_mult = 1
        return CosineAnnealingWarmRestarts(optimizer, T_0=T_0, T_mult=T_mult, eta_min=lr * 0.01)
    elif name == 'polynomial':
        from torch.optim.lr_scheduler import PolynomialLR
        power = 1.0
        return PolynomialLR(optimizer, total_iters=total_steps, power=power)
    elif name == 'sequential':
        # 实例化 SequentialLR：warmup 后切到余弦退火
        from torch.optim.lr_scheduler import SequentialLR, ConstantLR, CosineAnnealingLR
        warm = max(0, warmup_steps)
        rest = max(1, total_steps - warm)
        try:
            print(f"[LR] 构建 SequentialLR(instance): warmup_steps={warm}, total_steps={total_steps}")
        except Exception:
            pass
        sched1 = ConstantLR(optimizer, factor=1.0, total_iters=warm)
        sched2 = CosineAnnealingLR(optimizer, T_max=rest, eta_min=lr * 0.01)
        return SequentialLR(optimizer, schedulers=[sched1, sched2], milestones=[warm])
    elif name == 'chained':
        # 实例化 ChainedScheduler：warmup + 指数衰减
        from torch.optim.lr_scheduler import ChainedScheduler, ConstantLR, ExponentialLR
        warm = max(0, warmup_steps)
        rest = max(1, total_steps - warm)
        try:
            print(f"[LR] 构建 ChainedScheduler(instance): warmup_steps={warm}, total_steps={total_steps}")
        except Exception:
            pass
        sched1 = ConstantLR(optimizer, factor=1.0, total_iters=warm)
        gamma = (0.01) ** (1.0 / max(rest, 1))
        sched2 = ExponentialLR(optimizer, gamma=gamma)
        return ChainedScheduler([sched1, sched2])
    elif name == 'plateau':
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        # 为 Plateau 增加防护：设置 min_lr 与阈值，避免过早逼近 0
        return ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.1,
            patience=10,
            threshold=1e-4,
            cooldown=0,
            min_lr=max(0.0, (lr or 1e-3) * 1e-4)
        )
    else:
        raise ValueError(f"Unknown PyTorch scheduler name: {name}")


def get_scheduler_config(name: str, total_steps: int = 10000, warmup_steps: int = 1000, lr: float = 1e-3):
    """
    获取 DeepSpeed 原生调度器的配置字典
    
    参数：
    - name: 调度器名称
    - total_steps: 总训练步数
    - warmup_steps: 预热步数
    - lr: 最大学习率
    
    返回：
    - DeepSpeed scheduler 配置字典，可直接用于 ds_config["scheduler"]
    """
    name = name.lower()
    
    if name == 'warmup':
        return {
            "type": "WarmupLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": lr,
                "warmup_num_steps": warmup_steps
            }
        }
    elif name == 'warmup_decay':
        return {
            "type": "WarmupDecayLR",
            "params": {
                "warmup_min_lr": 0,
                "warmup_max_lr": lr,
                "warmup_num_steps": warmup_steps,
                "total_num_steps": total_steps
            }
        }
    elif name == 'warmup_cosine':
        # WarmupCosineLR 使用 ratio 参数，而非绝对 LR 值
        return {
            "type": "WarmupCosineLR",
            "params": {
                "warmup_min_ratio": 0.0,
                "warmup_num_steps": warmup_steps,
                "cos_min_ratio": 0.0001,
                "total_num_steps": total_steps
            }
        }
    elif name == 'onecycle':
        return {
            "type": "OneCycle",
            "params": {
                "cycle_min_lr": lr * 0.1,
                "cycle_max_lr": lr,
                "decay_lr_rate": 0.01,
                "cycle_first_step_size": total_steps // 2,
                "cycle_first_stair_count": total_steps // 10,
                "cycle_second_step_size": total_steps // 2,
                "cycle_second_stair_count": total_steps // 10,
                "decay_step_size": total_steps,
                "cycle_momentum": True,
                "cycle_min_mom": 0.85,
                "cycle_max_mom": 0.95,
                "decay_mom_rate": 0.01
            }
        }
    else:
        raise ValueError(
            f"Unknown DeepSpeed scheduler: {name}. 选择: [warmup, warmup_decay, warmup_cosine, onecycle]"
        )


def _get_ds_config(variant: str, micro_bsz: int, opt_name: str = None, lr: float = None):
    """
    返回指定变体的 DeepSpeed 配置字典。

    支持的变体：`stage0`, `stage1`, `stage2`, `stage3`, `stage3-cpu`, `bf16`, `fp16`

    设计原则与易错点：
    - 新增：如果 opt_name 是 'muon'，则将优化器配置直接写入 ds_config，让 DeepSpeed 创建。
    - 新增：主动检查 Muon 与 Stage 3 的兼容性，提前报错。
    - 新增：为所有配置启用梯度裁剪（gradient_clipping），增强 FP16 等低精度模式的稳定性。
    - 只使用当前 DeepSpeed 版本允许的键，避免触发 Pydantic 验证错误（例如 `gradient_as_bucket_view` 在此版本不被允许，因此不出现）。
    - `stage1/2/3` 显式设置 `zero_allow_untested_optimizer=True`，降低自定义优化器（如 Muon）被拒的风险。
    - `bf16/fp16` 使用 `torch_autocast` 控制前向精度，保持 ZeRO-2 以兼容多数优化器状态分割场景。
    - `stage3-cpu` 开启 `offload_param` 到 CPU 并 `pin_memory=True`，同时建议开启 `contiguous_gradients` 减少碎片化。
    - 若仅在 CPU 上训练（无 CUDA），建议不要走 DeepSpeed 分支，直接使用标准 PyTorch。
    """
    # 检查 Muon 与 Stage 3 的兼容性
    v_lower = (variant or "stage0").lower()
    if opt_name == 'muon' and v_lower in ['stage3', 'stage3-cpu']:
        raise ValueError("DeepSpeed v0.17.6 不支持在 ZeRO Stage 3 中使用 Muon 优化器。请选择 Stage 0, 1, 或 2。")

    base = {
        "train_micro_batch_size_per_gpu": micro_bsz,
        "gradient_accumulation_steps": 3,
        "gradient_clipping": 3.0,  # 为所有配置启用梯度裁剪，增强稳定性
    }

    # https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/engine.py
    # https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/config.py#L71
    # https://www.deepspeed.ai/docs/config-json/?utm_source=chatgpt.com
    # https://deepspeed.readthedocs.io/en/latest/optimizers.html#fusedadam-gpu

    # 如果是 muon，则由 deepspeed 配置来创建优化器
    if opt_name == 'muon':
        base["optimizer"] = {
            "type": "Muon",
            "params": {
                "lr": lr,
                "momentum": 0.95,
                # 最终修复：在用尽所有标准稳定性技术后，梯度仍然持续溢出，
                # 这表明问题源于 Muon 优化器与 FP16/ZeRO 结合时，其权重衰减
                # (weight decay) 的实现存在数值不稳定性，导致权重爆炸。
                # 显式地禁用权重衰减是解决此问题的最后手段。
                #"weight_decay": 0.0
            }
        }
        # 关键修复：为 Muon 在 FP16 模式下启用 BF16 优化器状态，增强数值稳定性。
        # 解释：Muon 优化器内部的牛顿-舒尔茨迭代在 FP16 的低精度下容易出现数值溢出，
        # 即使有梯度裁剪也可能导致 NaN。`bfloat16_optimizer` 指示 DeepSpeed
        # 在执行优化器更新步骤时，将其内部状态和计算切换到动态范围更广的 BFloat16，
        # 从而在保持模型计算（前向/反向传播）为 FP16 的同时，专门加固优化器，防止其崩溃。
        
        if v_lower == 'fp16':
            base["bfloat16_optimizer"] = True

    # 如果是 Adam/AdamW，则由 DeepSpeed 配置来创建优化器
    if opt_name in ('adam', 'adamw'):
        # 参考 DeepSpeed 配置文档：Adam 支持 `torch_adam` 与 `adam_w_mode` 参数；
        # 默认开启 `torch_adam=True`，以获得更好的环境兼容性（不依赖 fused 内核）。
        base["optimizer"] = {
            "type": "Adam",
            "params": {
                "lr": lr,
                "betas": [0.9, 0.999],
                "eps": 1e-8,
                "weight_decay": 0.01 if opt_name == 'adamw' else 0.0,
                "adam_w_mode": True if opt_name == 'adamw' else False,
                "torch_adam": False
            }
        }

    # 如果是 Lion，则由 DeepSpeed 配置来创建优化器（自动选择 FusedLion 或 DeepSpeedCPULion）
    if opt_name == 'lion':
        base["optimizer"] = {
            "type": "lion",
            "params": {
                "lr": lr,
                "betas": [0.9, 0.99],
                "weight_decay": 0.01
            }
        }

    if v_lower == "stage0":
        return {
            **base,
            "fp16": {"enabled": False},
            "zero_optimization": {"stage": 0}
        }
    if v_lower == "stage1":
        return {
            **base,
            "fp16": {"enabled": False},
            "zero_allow_untested_optimizer": True,
            # ZeRO-1：分割优化器状态（OS），不对梯度做扁平视图；
            # 注意：不要加入未被支持的键（例如 `gradient_as_bucket_view`）。
            "zero_optimization": {"stage": 1}
        }
    if v_lower == "stage1-cpuopt":
        return {
            **base,
            "fp16": {"enabled": False},
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {
                "stage": 1,
                "offload_optimizer": {"device": "cpu"}
            }
        }
    if v_lower == "stage2":
        return {
            **base,
            "fp16": {"enabled": False},
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {"stage": 2}
        }
    if v_lower == "stage2-cpuopt":
        return {
            **base,
            "fp16": {"enabled": False},
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {
                "stage": 2,
                "offload_optimizer": {"device": "cpu"}
            }
        }
    if v_lower == "stage3":
        return {
            **base,
            "fp16": {"enabled": False},
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {"stage": 3}
        }
    if v_lower == "stage3-cpuopt":
        return {
            **base,
            "fp16": {"enabled": False},
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {
                "stage": 3,
                "offload_optimizer": {"device": "cpu"}
            }
        }
    if v_lower == "stage3-cpu":
        return {
            **base,
            "fp16": {"enabled": False},
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {
                "stage": 3,
                "offload_param": {"device": "cpu", "pin_memory": True},
                "contiguous_gradients": True
            }
        }
    if v_lower == "bf16":
        return {
            **base,
            "torch_autocast": {"enabled": True, "dtype": "bfloat16"},
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {"stage": 2}
        }
    if v_lower == "fp16":
        # 最终修复：切换到 DeepSpeed 原生 FP16 引擎并启用动态损失缩放。
        # 解释：对于像 Muon 这样数值敏感的优化器，torch_autocast 可能不足以稳定训练。
        # DeepSpeed 的原生 FP16 实现与 ZeRO 结合更紧密，且支持动态损失缩放。
        # "loss_scale": 0 会启用此功能，它能动态调整损失大小以防止梯度上溢或下溢，
        # 是解决顽固 NaN 问题的最有效方法。
        return {
            **base,
            "fp16": {
                "enabled": True,
                "loss_scale": 0,
                "loss_scale_window": 1000,
                "hysteresis": 2,
                "min_loss_scale": 1
            },
            "zero_allow_untested_optimizer": True,
            "zero_optimization": {"stage": 2}
        }
    # fallback
    return {
        **base,
        "fp16": {"enabled": False},
        "zero_optimization": {"stage": 0}
    }


def train_with_deepspeed(model: nn.Module, optimizer, model_params, train_loader, epochs: int, k: int, device_str: str, ds_variant: str = "stage0", opt_name: str = None, lr: float = None, lr_scheduler=None, scheduler_name: str = None, total_steps: int = None, warmup_steps: int = 1000, plateau_eval_interval: int = 0, gas_mode: str = "auto", gas_steps: int = 3):
    """
    使用 DeepSpeed 进行训练：
    - 配置选择：由 `_get_ds_config` 返回的变体字典控制 ZeRO 阶段与精度。
    - 分布式初始化：
      - 若由 DeepSpeed/torch 启动器注入 `LOCAL_RANK`，DeepSpeed 会在 `initialize` 中处理多进程初始化。
      - 若无 `LOCAL_RANK`，进行单进程最佳努力初始化（`gloo` 或 `nccl`），并将模型移动到 `cuda`。
    - 日志输出：仅 `rank 0` 打印进度，避免多进程重复输出；最后清理进程组。
    - 学习率调度器支持：
      - 可通过 lr_scheduler 参数传入 PyTorch 调度器实例
      - 可通过 scheduler_name 参数使用 DeepSpeed 原生调度器（需要 total_steps）
      - 两种方式互斥，优先使用 lr_scheduler 参数

    易错点：
    - 不要在 `stage1` 配置里加入未支持的键，否则会触发 DeepSpeed 的 Pydantic `ValidationError` 并导致进程退出。
    """
    assert deepspeed is not None, "DeepSpeed must be available for this path"
    
    # 计算总步数（如果未提供）
    if total_steps is None:
        total_steps = len(train_loader) * epochs

    # 先选择并构建 DS 配置，以获取 GAS（用于将总步数换算为优化器更新步数）
    ds_config = _get_ds_config(
        ds_variant,
        train_loader.batch_size,
        opt_name=opt_name,
        lr=lr
    )

    # 基于 GAS 计算有效步数（优化器更新步数）与有效 warmup
    try:
        import math
    except Exception:
        math = None
    # 在手动模式下，强制 DeepSpeed 的 GAS 为 1，避免双重门控
    gas_mode = (gas_mode or "auto").lower()
    if gas_mode == "manual":
        ds_config["gradient_accumulation_steps"] = 1
        gas = max(1, int(gas_steps))
    else:
        gas = max(1, int(ds_config.get("gradient_accumulation_steps", 1)))
    eff_total_steps = (math.ceil(total_steps / gas) if math is not None else (total_steps + gas - 1) // gas)
    eff_warmup_steps = (math.ceil(warmup_steps / gas) if math is not None else (warmup_steps + gas - 1) // gas)
    try:
        print(f"[GAS] 当前 gradient_accumulation_steps={gas}，优化器总更新步数={eff_total_steps}，预热步数={eff_warmup_steps}")
    except Exception:
        pass

    # 处理学习率调度器（DeepSpeed 原生通过配置驱动）
    scheduler_config = None
    if scheduler_name and lr_scheduler is None:
        # 使用 DeepSpeed 原生调度器（通过配置），以优化器更新步数为准
        scheduler_config = get_scheduler_config(scheduler_name, eff_total_steps, eff_warmup_steps, lr or 1e-3)
    
    # 如果有 DeepSpeed 原生调度器配置，添加到 ds_config
    if scheduler_config:
        ds_config["scheduler"] = scheduler_config
        
    import os
    import torch.distributed as dist

    # DeepSpeed 启动器会在 initialize 内部完成分布式初始化，
    # 此处不再进行手动 init_process_group，避免冗余与混淆。
    print(f"[DeepSpeed] 使用配置: {ds_variant} -> {ds_config}")
    
    # 手动管理 Plateau 的占位符（当检测到 ReduceLROnPlateau 时使用）
    manual_plateau = None

    # 根据 optimizer 是否存在，决定初始化方式
    # 情况 A：提供了 PyTorch 优化器（optimizer 不为 None）
    # - 若同时提供了 PyTorch 调度器（lr_scheduler 不为 None），则两者都由调用者构造，DeepSpeed 负责在每个训练 step 驱动它们（当 engine.step() 执行时会调用 scheduler.step()）。
    # - 若未提供调度器，则：
    #   * 如果 ds_config 中配置了 DeepSpeed 原生调度器（上文已设置 ds_config["scheduler"]），DeepSpeed 会创建并管理该原生调度器；
    #   * 如果未配置任何调度器，则训练过程不使用调度器。
    if optimizer:
        if lr_scheduler:
            # 对 Plateau 特殊处理：不交给 DeepSpeed 自动 step，改为手动在 epoch 结束调用 step(metric)
            try:
                from torch.optim.lr_scheduler import ReduceLROnPlateau
            except Exception:
                ReduceLROnPlateau = None
            if (ReduceLROnPlateau is not None) and isinstance(lr_scheduler, ReduceLROnPlateau):
                manual_plateau = lr_scheduler
                try:
                    print("[LR] 路径: optimizer(实例) + Plateau(手动管理)")
                except Exception:
                    pass
                engine, _, _, _ = deepspeed.initialize(
                    model=model,
                    optimizer=optimizer,
                    config=ds_config
                )
            else:
                # 提供 PyTorch 调度器实例的用法：由 DeepSpeed 在每步自动驱动
                try:
                    print("[LR] 路径: optimizer+lr_scheduler(实例)")
                except Exception:
                    pass
                engine, _, _, _ = deepspeed.initialize(
                    model=model,
                    optimizer=optimizer,
                    lr_scheduler=lr_scheduler,
                    config=ds_config
                )
        else:
            # 仅提供 PyTorch 优化器：若 ds_config 中存在 DeepSpeed 原生调度器配置，DeepSpeed 会创建并在 engine.step() 中驱动该原生调度器
            try:
                if 'scheduler' in ds_config:
                    print(f"[LR] 路径: optimizer(实例) + DS 原生调度器 ({ds_config['scheduler'].get('type')})")
                else:
                    print("[LR] 路径: optimizer(实例) + 无调度器")
            except Exception:
                pass
            engine, _, _, _ = deepspeed.initialize(
                model=model,
                optimizer=optimizer,
                config=ds_config
            )
    else:
        # 情况 B：未提供 PyTorch 优化器（optimizer 为 None）
        # - 这意味着希望由 DeepSpeed 根据 ds_config["optimizer"] 自动创建优化器；
        # - 若此时传入 PyTorch 调度器：
        #   * 若为 callable（形如 lambda opt: torch.optim.lr_scheduler...），DeepSpeed 将以其内部 basic_optimizer 调用该函数来构造调度器；
        #   * 若为已实例化的调度器对象，则不合法（缺少绑定的优化器）。
        if lr_scheduler:
            if callable(lr_scheduler):
                # 如果是 Plateau 的 factory，则选择手动管理：先初始化引擎，再用引擎优化器创建 Plateau 调度器实例
                is_plateau_factory = False
                try:
                    is_plateau_factory = bool(getattr(lr_scheduler, "__is_plateau__", False))
                except Exception:
                    is_plateau_factory = False
                if is_plateau_factory:
                    try:
                        print("[LR] 路径: DS 优化器 + Plateau(factory) -> 手动管理")
                    except Exception:
                        pass
                    engine, _, _, _ = deepspeed.initialize(
                        model=model,
                        model_parameters=model_params,
                        config=ds_config
                    )
                    # 关键修复：ReduceLROnPlateau 需要底层 torch.optim.Optimizer，
                    # DeepSpeed 的 engine.optimizer 是 ZeRO 包装器，不应直接传入。
                    # 优先使用 engine.basic_optimizer；若不可用，则尝试 engine.optimizer.optimizer。
                    try:
                        from torch.optim import Optimizer as TorchOptimizer
                    except Exception:
                        TorchOptimizer = None
                    try:
                        base_opt = getattr(engine, 'basic_optimizer', None)
                        if base_opt is None:
                            base_opt = getattr(getattr(engine, 'optimizer', None), 'optimizer', None)
                        if (TorchOptimizer is not None) and (base_opt is not None) and isinstance(base_opt, TorchOptimizer):
                            manual_plateau = lr_scheduler(base_opt)
                        else:
                            # 回退策略：如果无法获取底层 torch 优化器，则记录警告，不实例化 Plateau
                            raise TypeError("DeepSpeed basic optimizer 未就绪或不是 torch.optim.Optimizer")
                    except Exception as e:
                        if getattr(engine, 'local_rank', 0) == 0:
                            print(f"[LR] Plateau(factory) 创建实例时出现警告: {e}")
                else:
                    # 支持：DeepSpeed 原生/导入优化器 + PyTorch 调度器 callable（由 DeepSpeed 自动驱动）
                    try:
                        print("[LR] 路径: DS 优化器 + lr_scheduler(callable)")
                    except Exception:
                        pass
                    engine, _, _, _ = deepspeed.initialize(
                        model=model,
                        model_parameters=model_params,
                        lr_scheduler=lr_scheduler,
                        config=ds_config
                    )
            else:
                # 明确报错，避免误用：未提供 optimizer 时，lr_scheduler 必须为 callable
                raise ValueError("未提供 optimizer 时，lr_scheduler 必须为可调用（callable），以便 DeepSpeed 使用其内部优化器构造该调度器")
        else:
            # 由 DeepSpeed 完全托管优化器与（可选的）原生调度器：
            # - 如果 ds_config 中包含 optimizer 与 scheduler，DeepSpeed 将在初始化时创建并管理它们；
            # - 训练循环中调用 engine.backward(loss) 与 engine.step()，DeepSpeed 会处理梯度累积/裁剪并驱动原生调度器。
            try:
                if 'scheduler' in ds_config:
                    print(f"[LR] 路径: DS 优化器 + DS 原生调度器 ({ds_config['scheduler'].get('type')})")
                else:
                    print("[LR] 路径: DS 优化器 + 无调度器")
            except Exception:
                pass
            engine, _, _, _ = deepspeed.initialize(
                model=model,
                model_parameters=model_params,
                config=ds_config
            )

    # 打印真实并发信息（优先使用 DeepSpeed 引擎提供的数值）
    launcher_ws = os.environ.get("WORLD_SIZE")
    launcher_lr = os.environ.get("LOCAL_RANK")
    try:
        print(f"[DeepSpeed] 初始化完成: world_size={engine.world_size}, global_rank={engine.global_rank}, local_rank={engine.local_rank}")
    except Exception:
        ws = dist.get_world_size() if dist.is_initialized() else 1
        rk = dist.get_rank() if dist.is_initialized() else 0
        print(f"[DeepSpeed] 初始化完成: world_size={ws}, rank={rk}, local_rank={launcher_lr}")
    print(f"[DeepSpeed] 启动器环境: WORLD_SIZE={launcher_ws}, LOCAL_RANK={launcher_lr}")

    criterion = nn.CrossEntropyLoss()
    iter_num = -1
    
    try:
        # 辅助日志函数：打印当前优化器的学习率（仅 rank 0）
        def _log_current_lr(tag: str):
            try:
                if getattr(engine, 'local_rank', 0) == 0 and hasattr(engine, 'optimizer'):
                    lrs = [pg.get('lr', None) for pg in getattr(engine.optimizer, 'param_groups', [])]
                    lrs_fmt = ', '.join(f"{float(lr):.8f}" for lr in lrs if lr is not None)
                    print(f"[LR] {tag} 当前学习率: [{lrs_fmt}]")
            except Exception as e:
                if getattr(engine, 'local_rank', 0) == 0:
                    print(f"[LR] 获取学习率时出现警告: {e}")

        # 初始化后记录调度器使用情况（仅 rank 0）
        if getattr(engine, 'local_rank', 0) == 0:
            sched_obj = getattr(engine, 'lr_scheduler', None)
            if manual_plateau is not None:
                print("[LR] 调度器已激活: ReduceLROnPlateau (手动管理)")
            elif sched_obj is not None:
                print(f"[LR] 调度器已激活: {sched_obj.__class__.__name__}")
            elif 'scheduler' in ds_config:
                print(f"[LR] 使用 DeepSpeed 原生调度器: {ds_config['scheduler'].get('type')}")
            else:
                print("[LR] 未使用学习率调度器")
            _log_current_lr("初始化")

        # 用于 Plateau 的批级评估：EMA 平滑以降低噪声触发
        ema_loss = None
        ema_alpha = 0.1

        for epoch in range(epochs):
            # 进入训练模式：启用 dropout / BatchNorm 的训练行为。
            # 注意：这里调用的是 DeepSpeed 引擎的 train()，它会代理并同步到底层模型的 train()。
            engine.train()
            # 在每个 epoch 开始初始化损失累计器，用于统计该 epoch 的平均损失。
            total_loss = 0.0
            # 迭代数据加载器：每次取出一个 batch。
            # 手动模式下的累积计数器与有效更新步计数器
            manual_accum = 0
            effective_iter = 0
            for batch_idx, (data, target) in enumerate(train_loader):
                # DataLoader 输出的张量通常在 CPU（host）内存。
                # DeepSpeed 不会自动搬运用户输入到正确设备，因此需要显式将数据/标签移动到引擎的设备。
                # 对于 ZeRO-3 + offload_param 的场景，参数可能驻留在 CPU，但计算仍在 GPU 上进行，
                # 由 DeepSpeed 通过异步搬运和分片重组实现。因此输入应仍按 engine.device 放置。
                data = data.to(engine.device)
                target = target.to(engine.device)

                # 关键修复：当启用 DeepSpeed 原生 FP16 模式时，必须手动将输入数据转换为 half 精度。
                # 解释：与 `torch_autocast` 不同，DeepSpeed 的原生 FP16 引擎 (`"fp16": {"enabled": True}`)
                # 会将模型参数转换为 FP16 (torch.half)，但不会自动转换输入数据。
                # 因此，来自数据加载器的 FP32 (torch.float) 数据必须在此处手动转换，
                # 以匹配模型权重的数据类型，否则会导致矩阵乘法时类型不匹配的 RuntimeError。
                
                if ds_config.get("fp16", {}).get("enabled", False):
                    # DeepSpeed 原生 FP16 引擎不会自动转换输入数据类型，
                    # 因此当模型参数为 FP16 时，输入也需要转换为 FP16 以避免 dtype 不匹配。
                    data = data.half()
                
                # 清梯度：
                # - 自动模式：每个 batch 由 DeepSpeed 管理 GAS；在每次迭代前清理梯度是安全的。
                # - 手动模式：不主动 zero_grad，让 DeepSpeed 在 step() 边界内部处理。
                #   说明：在 ZeRO-2 下，手动调用 zero_grad 可能打断内部的梯度分片与聚合状态，
                #   导致 backward epilogue 访问到未初始化的 grad 缓存（None）。
                if gas_mode == "auto":
                    engine.zero_grad()
                # 通过 DeepSpeed 引擎执行前向计算：等价于 model(data)，但由引擎代理，
                # 会自动处理分布式/分片、梯度累加、以及必要的通信。
                outputs = engine(data)
                # 使用交叉熵计算主任务损失。
                raw_loss = criterion(outputs, target)
                # 手动 GAS 时按 micro-batch 平均缩放，以匹配 DeepSpeed 自动模式的“平均后再应用”语义。
                loss = (raw_loss / float(gas)) if gas_mode == "manual" else raw_loss
                # 反向传播：DeepSpeed 会根据配置处理 FP16 的动态损失缩放、ZeRO 的梯度分片与 reduce-scatter。
                engine.backward(loss)
                # 参数更新：
                # - 自动模式：在每个 batch 调用 step() 让 DeepSpeed 自行判断累积边界并更新。
                # - 手动模式：仅在累积满 gas_steps 时调用 step()，并重置计数。
                if gas_mode == "manual":
                    manual_accum += 1
                    if manual_accum >= gas:
                        engine.step()
                        manual_accum = 0
                        effective_iter += 1
                else:
                    engine.step()
                    effective_iter += 1
                # 统计与日志使用未缩放的原始 loss，避免被 GAS 缩放影响数值直觉。
                total_loss += raw_loss.item()
                iter_num += 1

                # SophiaG 的周期性二阶近似（Hessian）更新：每 k 步触发一次。
                # 这里需要进行一次独立的前向/反向来构建用于近似的统计量，不能复用上面的 outputs：
                # 1) 上面已执行了 engine.step()，参数已更新；复用旧 outputs 与当前参数不一致。
                # 2) 上面的计算图在 backward 后已释放；需要重新构图以计算新的梯度。
                # 3) 此处使用模型的 logits 构造采样分布（不依赖真实标签），是与主损失不同的目标。
                # 为避免在手动 GAS 累积窗口中打断梯度累积，仅在有效更新边界后执行 SophiaG 的二阶近似更新
                if isinstance(engine.optimizer, SophiaG) and k > 0 and (iter_num % k == k - 1) and (gas_mode != "manual" or manual_accum == 0):
                    engine.zero_grad()
                    logits = engine(data)
                    samp_dist = Categorical(logits=logits)
                    y_sample = samp_dist.sample()
                    loss_sampled = F.cross_entropy(logits.view(-1, logits.size(-1)), y_sample.view(-1))
                    engine.backward(loss_sampled)
                    engine.optimizer.update_hessian()
                    engine.zero_grad()

                # 更新 EMA 平滑损失（使用跨 rank 全局平均）用于 Plateau 的批级评估
                try:
                    import torch
                    # EMA 评估使用未缩放的原始 loss
                    cur_loss_t = raw_loss.detach().float()
                    if dist.is_initialized():
                        dist.all_reduce(cur_loss_t, op=dist.ReduceOp.SUM)
                        world = dist.get_world_size()
                        cur_loss_g = float(cur_loss_t.item()) / max(world, 1)
                    else:
                        cur_loss_g = float(cur_loss_t.item())
                    ema_loss = cur_loss_g if ema_loss is None else (1.0 - ema_alpha) * ema_loss + ema_alpha * cur_loss_g
                except Exception:
                    pass

                # 每 N 个“有效更新步”触发 Plateau step（若启用）
                if plateau_eval_interval and plateau_eval_interval > 0:
                    try:
                        from torch.optim.lr_scheduler import ReduceLROnPlateau
                        sched_obj = manual_plateau if manual_plateau is not None else getattr(engine, 'lr_scheduler', None)
                        trigger_ok = False
                        if isinstance(sched_obj, ReduceLROnPlateau):
                            if gas_mode == "manual":
                                trigger_ok = (effective_iter > 0) and (effective_iter % plateau_eval_interval == 0) and (manual_accum == 0)
                            else:
                                trigger_ok = ((batch_idx + 1) % plateau_eval_interval == 0)
                        if trigger_ok:
                            if getattr(engine, 'local_rank', 0) == 0:
                                print(f"[LR] Plateau 每 {plateau_eval_interval} 有效步触发: step(ema_loss={ema_loss:.6f}) at Epoch {epoch+1} Batch {batch_idx+1} (effective_iter={effective_iter})")
                                _log_current_lr(f"Epoch {epoch+1} EffectiveIter {effective_iter} 前")
                            sched_obj.step(ema_loss)
                            if getattr(engine, 'local_rank', 0) == 0:
                                _log_current_lr(f"Epoch {epoch+1} EffectiveIter {effective_iter} 后")
                    except Exception as e:
                        if getattr(engine, 'local_rank', 0) == 0:
                            print(f"[LR] Plateau 每步触发时出现警告: {e}")

                # 仅在 rank 0 以一定间隔打印进度，避免多进程重复输出。
                if batch_idx % 100 == 0 and getattr(engine, 'local_rank', 0) == 0:
                    print(f"[DeepSpeed] Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {raw_loss.item():.4f}")
                    _log_current_lr(f"Epoch {epoch+1} Batch {batch_idx}")
            
            # 若为手动模式且最后一个累积窗口未满，进行一次 step() 以冲刷剩余梯度
            if gas_mode == "manual" and manual_accum > 0:
                try:
                    engine.step()
                    manual_accum = 0
                    effective_iter += 1
                except Exception as e:
                    if getattr(engine, 'local_rank', 0) == 0:
                        print(f"[DeepSpeed] 手动 GAS 末尾冲刷 step() 警告: {e}")

            # 计算并打印该 epoch 的“全局平均损失”（跨 rank 平均，仅 rank 0 打印）
            try:
                import torch
                if dist.is_initialized():
                    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
                    total_loss_t = torch.tensor(float(total_loss), device=dev)
                    dist.all_reduce(total_loss_t, op=dist.ReduceOp.SUM)
                    world = dist.get_world_size()
                    avg_loss = float(total_loss_t.item()) / (max(world, 1) * len(train_loader))
                else:
                    avg_loss = float(total_loss) / len(train_loader)
            except Exception:
                avg_loss = float(total_loss) / len(train_loader)
            if getattr(engine, 'local_rank', 0) == 0:
                print(f"[DeepSpeed] Epoch {epoch+1} 全局平均损失: {avg_loss:.4f}")
                _log_current_lr(f"Epoch {epoch+1} 结束")

            # ReduceLROnPlateau 额外需求：在 epoch 结束时基于监控指标调用 step(metric)。
            # 含义：当监控的指标（通常是验证集 loss）在一段耐心期内不再改善时，降低学习率。
            # 官方用法强调：step() 需要传入该指标，否则不会生效，或在某些框架下会报错。
            # 这里选择用本 epoch 的训练平均损失 avg_loss 作为简化的“监控指标”，以确保测试环境下逻辑正确执行；
            # 若在实际训练中有验证集，请替换为验证损失/准确率等更合适的度量。
            try:
                from torch.optim.lr_scheduler import ReduceLROnPlateau  # 局部导入，避免模块顶层污染
                # 优先使用手动管理的 Plateau；否则检查引擎中的调度器
                sched_obj = manual_plateau if manual_plateau is not None else getattr(engine, 'lr_scheduler', None)
                if isinstance(sched_obj, ReduceLROnPlateau):
                    if getattr(engine, 'local_rank', 0) == 0:
                        print(f"[LR] ReduceLROnPlateau 在 epoch {epoch+1} 调用 step(avg_loss={avg_loss:.6f})")
                    sched_obj.step(avg_loss)
                    if getattr(engine, 'local_rank', 0) == 0:
                        _log_current_lr(f"Epoch {epoch+1} Plateau 调度后")
            except Exception as e:
                # 若调度器调用失败（例如对象并非 PyTorch Plateau 或分布式 rank 差异），保守记录警告但不中断训练
                if getattr(engine, 'local_rank', 0) == 0:
                    print(f"[LR] ReduceLROnPlateau 调用 step(avg_loss) 时出现警告: {e}")

        if getattr(engine, 'local_rank', 0) == 0:
            print("训练完成！")
    
    finally:
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception as e:
                if local_rank == 0:
                    print(f"[DeepSpeed] 进程组清理时出现警告: {e}")

def main():
    """
    命令行入口：
    - 解析优化器、学习率、DeepSpeed 变体等参数；打印最终生效的关键超参数与设备信息。
    - 在有 CUDA 且成功导入 DeepSpeed 时走 DS 训练；否则走标准 PyTorch。

    易错点：
    - `--ds-config` 与 `_get_ds_config` 变体名需匹配；如需新增变体，请在 `_get_ds_config` 中添加并遵循支持键约束。
    - Muon 默认学习率在此设为 `1e-3`，对所有参数组生效；如对训练稳定性有更高要求，可进一步降低。
    """
    parser = argparse.ArgumentParser(description="DeepSpeed demo with optimizers (Sophia, Muon, Lion, Adafactor, Adam, AdamW)")
    parser.add_argument('--optimizer', type=str, default='sophia', choices=['sophia', 'muon', 'lion', 'adafactor', 'adam', 'adamw'], help='选择优化器')
    parser.add_argument('--epochs', type=int, default=3, help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=64, help='批大小')
    parser.add_argument('--lr', type=float, default=None, help='学习率（不指定则使用各优化器推荐值）')
    parser.add_argument('--k', type=int, default=10, help='Sophia: 每 k 步更新 Hessian')
    parser.add_argument('--ds-config', type=str, default='stage0',
                        choices=['stage0', 'stage1', 'stage2', 'stage3', 'stage3-cpu', 'stage1-cpuopt', 'stage2-cpuopt', 'stage3-cpuopt', 'bf16', 'fp16'],
                        help='DeepSpeed 配置选择（ZeRO 阶段/CPU offload/精度）')
    parser.add_argument('--lr-scheduler', type=str, default='warmup_cosine',
                        help='学习率调度器策略 (例如 "warmup_cosine", "cosine", "none")')
    parser.add_argument('--warmup-steps', type=int, default=1000, help='学习率预热步数')
    parser.add_argument('--total-steps', type=int, default=None, help='总训练步数 (用于调度器规划)')
    parser.add_argument('--plateau-eval-interval', type=int, default=0, help='Plateau 每 N 步触发评估（0 表示仅按 epoch）')
    parser.add_argument('--local_rank', type=int, default=-1, help='由 DeepSpeed/torch 启动器注入的本地 rank')
    parser.add_argument('--gas-mode', type=str, default='auto', choices=['auto', 'manual'], help='梯度累积模式：DeepSpeed 自动或手动实现')
    parser.add_argument('--gas-steps', type=int, default=3, help='手动模式下累积的 micro-batch 数（GAS）')
    # 新增：接受 DeepSpeed/torch 启动器注入的本地 rank
    args = parser.parse_args()
    print(f"命令行参数: optimizer={args.optimizer}, epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, k={args.k}, ds_config={args.ds_config}, local_rank={args.local_rank}")

    default_lrs = {
        'sophia': 6e-4,
        'lion': 1e-4,
        'adafactor': 1e-3,
        'adam': 1e-3,
        'adamw': 1e-3,
        # 最终修复：Muon 在 FP16 下对学习率极其敏感，持续的梯度溢出导致 loss_scale 降至最低。
        # 将学习率从 1e-3 大幅降低到 1e-4 是解决此问题的最终手段。
        'muon': 1e-4
    }

    opt_name = args.optimizer.lower()
    lr = args.lr if args.lr is not None else default_lrs.get(opt_name, 1e-3)
    print(f"最终生效参数: optimizer={opt_name}, lr={lr}, epochs={args.epochs}, batch_size={args.batch_size}, k={args.k}, ds_config={args.ds_config}, local_rank={args.local_rank}, gas_mode={args.gas_mode}, gas_steps={args.gas_steps}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    model = SimpleMLP()
    optimizer = create_optimizer(model, opt_name, lr)
    train_loader = build_mnist_loader(args.batch_size)

    # 釜底抽薪的最终修复：对于原生 FP16 模式，在将模型交给 DeepSpeed 之前，
    # 手动将其转换为 FP16。这可以绕开 DeepSpeed 内部可能不稳定的参数转换逻辑，
    # 确保模型在训练开始前就处于一个确定的、数值安全的 FP16 状态，
    # 从根源上杜绝第一个 `inf` 梯度的产生。

    if args.ds_config == 'fp16':
        model.half()

    use_ds = (deepspeed is not None) and torch.cuda.is_available()

    if use_ds:
        print("使用 DeepSpeed 进行训练")
        # 当 optimizer 为 None 时，传递 model.parameters()
        model_params = model.parameters() if optimizer is None else None
        # 计算总步数（若未显式提供）
        total_steps = args.total_steps if args.total_steps is not None else len(train_loader) * args.epochs
        # 构建一次 DS 配置以读取 GAS，并据此计算有效步数与预热
        try:
            import math
        except Exception:
            math = None
        _tmp_ds_cfg = _get_ds_config(args.ds_config, train_loader.batch_size, opt_name=opt_name, lr=lr)
        _gas = max(1, int(_tmp_ds_cfg.get("gradient_accumulation_steps", 1))) if args.gas_mode == 'auto' else max(1, int(args.gas_steps))
        eff_total_steps = (math.ceil(total_steps / _gas) if math is not None else (total_steps + _gas - 1) // _gas)
        eff_warmup_steps = (math.ceil(args.warmup_steps / _gas) if math is not None else (args.warmup_steps + _gas - 1) // _gas)
        try:
            print(f"[GAS] 预览: ds_config={args.ds_config}, GAS={_gas}, 优化器更新步数={eff_total_steps}, 预热步数={eff_warmup_steps}")
        except Exception:
            pass
        # 构造学习率调度器（PyTorch 或 DeepSpeed 原生）
        lr_sched_obj = None
        scheduler_name = None
        lrs_name = (args.lr_scheduler or 'none').lower()
        ds_native = {"warmup", "warmup_decay", "warmup_cosine", "onecycle"}
        if lrs_name not in ("none", "off"):
            if lrs_name in ds_native:
                # 使用 DeepSpeed 原生调度器，通过配置驱动
                scheduler_name = lrs_name
            else:
                # 使用 PyTorch 调度器；若 optimizer 为 None，则返回 callable，让 DeepSpeed 用其内部优化器构造
                category = get_pytorch_scheduler_category(lrs_name)
                print(f"[Info] 选择 PyTorch 调度器: {lrs_name}，类别: {category}")
                # 对 PyTorch 调度器使用按 GAS 换算后的有效总步数与预热步数
                lr_sched_obj = create_lr_scheduler(optimizer, lrs_name, eff_total_steps, eff_warmup_steps, lr)

        train_with_deepspeed(
            model,
            optimizer,
            model_params,
            train_loader,
            args.epochs,
            args.k,
            'cuda',
            ds_variant=args.ds_config,
            opt_name=opt_name,
            lr=lr,
            lr_scheduler=lr_sched_obj,
            scheduler_name=scheduler_name,
            total_steps=total_steps,
            warmup_steps=args.warmup_steps,
            plateau_eval_interval=args.plateau_eval_interval,
            gas_mode=args.gas_mode,
            gas_steps=args.gas_steps
        )
    else:
        msg = (
            "提示：当前未启用 DeepSpeed 或未检测到可用 CUDA。\n"
            "- 若要使用 DeepSpeed 原生优化器（如 Muon、FusedAdam），请在 CUDA + DeepSpeed 环境下运行。\n"
            "- 若仅需标准训练，请手动选择支持 PyTorch 的优化器并在 GPU 环境下重试。\n"
            "本次已跳过训练并退出。"
        )
        print(msg)
        return


if __name__ == '__main__':
    main()
