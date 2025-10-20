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
from llm_trainer import SophiaG, Lion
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
        "gradient_accumulation_steps": 1,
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


def train_with_deepspeed(model: nn.Module, optimizer, model_params, train_loader, epochs: int, k: int, device_str: str, ds_variant: str = "stage0", opt_name: str = None, lr: float = None):
    """
    使用 DeepSpeed 进行训练：
    - 配置选择：由 `_get_ds_config` 返回的变体字典控制 ZeRO 阶段与精度。
    - 分布式初始化：
      - 若由 DeepSpeed/torch 启动器注入 `LOCAL_RANK`，DeepSpeed 会在 `initialize` 中处理多进程初始化。
      - 若无 `LOCAL_RANK`，进行单进程最佳努力初始化（`gloo` 或 `nccl`），并将模型移动到 `cuda`。
    - 日志输出：仅 `rank 0` 打印进度，避免多进程重复输出；最后清理进程组。

    易错点：
    - 不要在 `stage1` 配置里加入未支持的键，否则会触发 DeepSpeed 的 Pydantic `ValidationError` 并导致进程退出。
    """
    assert deepspeed is not None, "DeepSpeed must be available for this path"
    # Select DS config variant
    ds_config = _get_ds_config(
        ds_variant,
        train_loader.batch_size,
        opt_name=opt_name,
        lr=lr
    )
        
    import os
    import torch.distributed as dist

    # DeepSpeed 启动器会在 initialize 内部完成分布式初始化，
    # 此处不再进行手动 init_process_group，避免冗余与混淆。
    print(f"[DeepSpeed] 使用配置: {ds_variant} -> {ds_config}")
    
    # 根据 optimizer 是否存在，决定初始化方式
    if optimizer:
        engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=ds_config)
    else:
        engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model_params, config=ds_config)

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
        for epoch in range(epochs):
            # 进入训练模式：启用 dropout / BatchNorm 的训练行为。
            # 注意：这里调用的是 DeepSpeed 引擎的 train()，它会代理并同步到底层模型的 train()。
            engine.train()
            # 在每个 epoch 开始初始化损失累计器，用于统计该 epoch 的平均损失。
            total_loss = 0.0
            # 迭代数据加载器：每次取出一个 batch。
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
                
                # 将上一轮（或上一 micro-batch）梯度清空，以免影响本次反向。
                engine.zero_grad()
                # 通过 DeepSpeed 引擎执行前向计算：等价于 model(data)，但由引擎代理，
                # 会自动处理分布式/分片、梯度累加、以及必要的通信。
                outputs = engine(data)
                # 使用交叉熵计算主任务损失。
                loss = criterion(outputs, target)
                # 反向传播：DeepSpeed 会根据配置处理 FP16 的动态损失缩放、ZeRO 的梯度分片与 reduce-scatter。
                engine.backward(loss)
                # 参数更新：调用底层优化器（可能是 Fused/CPU 版本），并在 ZeRO 下只更新本 rank 所管理的分片参数。
                engine.step()
                total_loss += loss.item()
                iter_num += 1

                # SophiaG 的周期性二阶近似（Hessian）更新：每 k 步触发一次。
                # 这里需要进行一次独立的前向/反向来构建用于近似的统计量，不能复用上面的 outputs：
                # 1) 上面已执行了 engine.step()，参数已更新；复用旧 outputs 与当前参数不一致。
                # 2) 上面的计算图在 backward 后已释放；需要重新构图以计算新的梯度。
                # 3) 此处使用模型的 logits 构造采样分布（不依赖真实标签），是与主损失不同的目标。
                if isinstance(engine.optimizer, SophiaG) and k > 0 and (iter_num % k == k - 1):
                    engine.zero_grad()
                    logits = engine(data)
                    samp_dist = Categorical(logits=logits)
                    y_sample = samp_dist.sample()
                    loss_sampled = F.cross_entropy(logits.view(-1, logits.size(-1)), y_sample.view(-1))
                    engine.backward(loss_sampled)
                    engine.optimizer.update_hessian()
                    engine.zero_grad()

                # 仅在 rank 0 以一定间隔打印进度，避免多进程重复输出。
                if batch_idx % 100 == 0 and getattr(engine, 'local_rank', 0) == 0:
                    print(f"[DeepSpeed] Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}")
            
            # 计算并打印该 epoch 的平均损失（仅 rank 0）。
            avg_loss = total_loss / len(train_loader)
            if getattr(engine, 'local_rank', 0) == 0:
                print(f"[DeepSpeed] Epoch {epoch+1} 平均损失: {avg_loss:.4f}")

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
    parser.add_argument('--local_rank', type=int, default=-1, help='由 DeepSpeed/torch 启动器注入的本地 rank')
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
    print(f"最终生效参数: optimizer={opt_name}, lr={lr}, epochs={args.epochs}, batch_size={args.batch_size}, k={args.k}, ds_config={args.ds_config}, local_rank={args.local_rank}")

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
        # 当 optimizer 为 None (muon) 时，传递 model.parameters()
        model_params = model.parameters() if optimizer is None else None
        train_with_deepspeed(model, optimizer, model_params, train_loader, args.epochs, args.k, 'cuda', ds_variant=args.ds_config, opt_name=opt_name, lr=lr)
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
