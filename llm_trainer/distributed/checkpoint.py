"""
检查点管理模块

该模块提供了统一的检查点管理接口，支持模型、优化器状态的保存和加载。
主要功能包括：
1. 模型和优化器状态的保存与加载
2. 最佳检查点的管理
3. 训练步数的持久化
4. DeepSpeed 分布式训练的检查点支持

主要特性：
- 支持 DeepSpeed ZeRO 优化器状态分片
- 自动管理检查点数量，避免磁盘空间浪费
- 支持最佳模型检查点的单独保存
- 提供评估模式的检查点加载功能
"""

import os
from typing import Optional, Union
import shutil
from glob import glob
import torch
from torch import nn
from torch.optim import Optimizer

from .parallel import DsParallel
from ..optimization.scheduler_factory import LRScheduler
from ..infrastructure.tools import TrainerTools

# 尝试导入 DeepSpeed 相关模块
try:
    import deepspeed
    from deepspeed import DeepSpeedEngine
    from deepspeed.utils.zero_to_fp32 import get_fp32_state_dict_from_zero_checkpoint
except ImportError:
    # 如果 DeepSpeed 未安装，设置为 None，在使用时会抛出错误
    deepspeed = None
    DeepSpeedEngine = None
    get_fp32_state_dict_from_zero_checkpoint = None

DEFAULT_CHECKPOINT_NAME = "checkpoint.pth"

# 新增：通用辅助函数，增强健壮性与可测试性

def _safe_int_env(var_name: str, default: int) -> int:
    """安全解析整型环境变量；非法或缺失时返回默认值。
    约定：<=0 表示不进行清理（保留全部）。
    """
    try:
        return int(os.environ.get(var_name, str(default)))
    except Exception:
        return default


def _list_ckpt_tags(ckpt_dir: str) -> list:
    """列出 ckpt_dir 下的所有 global_* 目录，并按 mtime 升序返回（最旧在前）。"""
    try:
        paths = glob(os.path.join(ckpt_dir, "global_*"))
        return sorted(paths, key=os.path.getmtime)
    except Exception:
        return []


def _read_latest_tag(ckpt_dir: str) -> Optional[str]:
    """读取 latest 文件中的 tag；为空或缺失时回退为最新的 global_* 目录名。"""
    latest_path = os.path.join(ckpt_dir, "latest")
    tag: Optional[str] = None
    if os.path.exists(latest_path):
        try:
            content = open(latest_path, "r").read().strip()
            tag = content if content else None
        except Exception:
            tag = None
    if not tag:
        # Fallback: 使用最新（mtime 最大）的 global_* 目录名
        tags = _list_ckpt_tags(ckpt_dir)
        if tags:
            tag = os.path.basename(tags[-1])
    return tag


def _cleanup_old_checkpoints(ckpt_dir: str, max_to_keep: int) -> None:
    """仅在主进程执行：清理超过保留数量的最旧 global_* 目录。
    - max_to_keep <= 0: 不做清理。
    - 安静失败：任何异常不影响训练流程。
    """
    if max_to_keep <= 0:
        return
    tags = _list_ckpt_tags(ckpt_dir)
    if len(tags) <= max_to_keep:
        return
    # 需要删除的个数
    to_delete = len(tags) - max_to_keep
    for path in tags[:to_delete]:
        try:
            shutil.rmtree(path)
        except Exception:
            # 静默处理
            pass


def _copy_best_checkpoint_from_latest(ckpt_dir: str, best_dir: str) -> bool:
    """将 latest 指向的 tag（或回退到最新 tag）复制到 best_dir，仅复制该 tag 子目录，并写入 latest 文件。
    返回 True 表示复制成功，False 表示未执行或失败。
    """
    try:
        if not os.path.exists(ckpt_dir):
            return False
        tag = _read_latest_tag(ckpt_dir)
        if not tag:
            return False
        src_tag_dir = os.path.join(ckpt_dir, tag)
        if not os.path.exists(src_tag_dir):
            return False
        # 准备目标目录：清空后重建，并仅复制该 tag
        if os.path.exists(best_dir):
            try:
                shutil.rmtree(best_dir)
            except Exception:
                pass
        os.makedirs(best_dir, exist_ok=True)
        dst_tag_dir = os.path.join(best_dir, tag)
        shutil.copytree(src_tag_dir, dst_tag_dir)
        # 写入 latest 文件，确保可被 DeepSpeed 识别
        with open(os.path.join(best_dir, "latest"), "w") as f:
            f.write(tag)
        return True
    except Exception:
        return False


def save_ds_checkpoint(model: nn.Module):
    """
    保存 DeepSpeed 模型检查点
    
    该函数专门用于保存 DeepSpeed 训练的模型检查点，包括模型参数、优化器状态等。
    同时会自动管理检查点数量，删除过旧的检查点以节省磁盘空间。
    
    Args:
        model (nn.Module): DeepSpeed 包装的模型，必须是 DeepSpeedEngine 实例
        
    Environment Variables:
        DIST_CHECKPOINT_DIR (str): 检查点保存目录，默认为 'checkpoint'
        CKPT_MAX_TO_KEEP (str): 最多保留的检查点数量，默认为 '2'；<=0 表示不清理
        
    Note:
        - 只有主进程会执行检查点清理操作
        - 所有进程都会等待检查点清理完成后再继续
        - 检查点包含模型参数、优化器状态、学习率调度器状态等完整训练状态
    """
    if DeepSpeedEngine is None:
        raise ImportError("DeepSpeed is not installed. Please install DeepSpeed to use this function.")
    
    assert isinstance(model, DeepSpeedEngine), "Model must be a DeepSpeedEngine instance"
    ckpt_dir = os.environ.get('DIST_CHECKPOINT_DIR', 'checkpoint')

    try:
        model.save_checkpoint(save_dir=ckpt_dir)
    except Exception as e:
        # 静默处理保存错误，避免训练中断
        pass

    # 只在主进程上执行检查点清理操作（健壮处理 env）
    if TrainerTools().parallel.is_main_process:
        max_to_keep = _safe_int_env('CKPT_MAX_TO_KEEP', 2)
        _cleanup_old_checkpoints(ckpt_dir, max_to_keep)

    TrainerTools().parallel.wait('remove old ds checkpoint')


def load_ds_checkpoint(
        model: nn.Module,
        load_module_only: bool = False
):
    """
    加载 DeepSpeed 模型检查点
    
    从指定目录加载 DeepSpeed 检查点，恢复模型和优化器状态以继续训练。
    
    Args:
        model (nn.Module): DeepSpeed 包装的模型，必须是 DeepSpeedEngine 实例
        load_module_only (bool): 是否只加载模型参数，不加载优化器状态
                               - True: 只加载模型参数，适用于推理或微调
                               - False: 加载完整状态，适用于恢复训练
                               
    Environment Variables:
        DIST_CHECKPOINT_DIR (str): 检查点加载目录，默认为 'checkpoint'
        
    Note:
        - 如果检查点目录不存在，函数会静默返回，不会抛出错误
        - 加载的检查点必须与当前模型结构和 DeepSpeed 配置兼容
    """
    if DeepSpeedEngine is None:
        raise ImportError("DeepSpeed is not installed. Please install DeepSpeed to use this function.")
    
    assert isinstance(model, DeepSpeedEngine), "Model must be a DeepSpeedEngine instance"
    
    # 获取检查点加载目录
    ckpt_dir = os.environ.get('DIST_CHECKPOINT_DIR', 'checkpoint')

    # 如果检查点目录存在，则加载检查点
    if os.path.exists(ckpt_dir):
        model.load_checkpoint(load_dir=ckpt_dir, load_module_only=load_module_only)


def load_ds_checkpoint_for_eval(model: nn.Module):
    """
    为评估模式加载 DeepSpeed 检查点
    
    该函数专门用于评估模式，将 DeepSpeed ZeRO 检查点转换为 FP32 状态字典并加载到模型中。
    这种方式适用于推理和评估，不需要保持 DeepSpeed 的分布式状态。
    
    Args:
        model (nn.Module): 要加载检查点的模型（普通 PyTorch 模型，非 DeepSpeedEngine）
        
    Environment Variables:
        DIST_CHECKPOINT_DIR (str): 检查点目录，默认为 'checkpoint'
        
    Note:
        - 该函数会将分片的 ZeRO 检查点合并为完整的 FP32 状态字典
        - 适用于单 GPU 推理或评估场景
        - 模型必须是普通的 PyTorch 模型，而非 DeepSpeedEngine 实例
        
    Raises:
        ImportError: 如果 DeepSpeed 未安装
    """
    if get_fp32_state_dict_from_zero_checkpoint is None:
        raise ImportError("DeepSpeed is not installed. Please install DeepSpeed to use this function.")
    
    # 获取检查点目录
    ckpt_dir = os.environ.get('DIST_CHECKPOINT_DIR', 'checkpoint')
    
    # 从 ZeRO 检查点提取 FP32 状态字典
    state_dict = get_fp32_state_dict_from_zero_checkpoint(ckpt_dir)
    
    # 加载状态字典到模型
    model.load_state_dict(state_dict)


def save_checkpoint(
        model: nn.Module,
        optimizer: Optional[Optimizer] = None
):
    """
    保存模型检查点
    
    统一的检查点保存接口，目前只支持 DeepSpeed 后端。
    
    Args:
        model (nn.Module): 要保存的模型
        optimizer (Optional[Optimizer]): 优化器（DeepSpeed 模式下会被忽略）
        
    Note:
        - 目前只支持 DeepSpeed 训练模式
        - DeepSpeed 模式下，优化器状态会自动包含在检查点中
    """
    # 目前只支持 DeepSpeed 后端
    save_ds_checkpoint(model)


def save_best_checkpoint(
        current_loss: float,
        last_best_checkpoint_loss: Optional[float] = None
) -> bool:
    """
    保存最佳检查点
    
    根据当前损失值判断是否需要保存最佳检查点。如果当前损失优于历史最佳损失，
    则将 latest 对应的 tag 复制为最佳检查点（仅复制该 tag），从而与“最近 n 个 checkpoint”共存。
    
    Args:
        current_loss (float): 当前训练的损失值
        last_best_checkpoint_loss (Optional[float]): 上一次最佳检查点的损失值
                                                   如果为 None，则认为这是第一次保存
                                                    
    Returns:
        bool: 是否保存了新的最佳检查点
              - True: 当前损失更优，已保存新的最佳检查点
              - False: 当前损失未改善，或者禁用了最佳检查点保存
              
    Environment Variables:
        SAVE_BEST_CHECKPOINT (str): 是否启用最佳检查点保存，'1' 为启用，其他值为禁用
        DIST_CHECKPOINT_DIR (str): 检查点目录，默认为 'checkpoint'
        
    Note:
        - 只有主进程会执行最佳检查点的保存操作
        - 最佳检查点目录名为原检查点目录名加 '_best' 后缀
        - 所有进程都会等待最佳检查点保存完成
        - 如果保存过程中出现错误，会静默处理，不会中断训练
    """
    if os.environ.get('SAVE_BEST_CHECKPOINT', '1') != '1':
        return False

    need_replace = (last_best_checkpoint_loss is None) or (current_loss <= last_best_checkpoint_loss)

    if need_replace and TrainerTools().parallel.is_main_process:
        try:
            checkpoint_dir = os.environ.get('DIST_CHECKPOINT_DIR', 'checkpoint')
            best_checkpoint_dir = (f"{checkpoint_dir[:-1]}_best" if checkpoint_dir.endswith('/')
                                   else f"{checkpoint_dir}_best")
            # 仅复制 latest 指向的 tag，避免复制整个目录导致冗余
            _copy_best_checkpoint_from_latest(checkpoint_dir, best_checkpoint_dir)
        except Exception:
            pass

    TrainerTools().parallel.wait('save best checkpoint')
    return need_replace


def load_checkpoint(
        model: nn.Module,
        optimizer: Optional[Optimizer] = None,
        device: Optional[Union[torch.device, str]] = None,
        load_module_only: bool = False
):
    """
    加载模型检查点
    
    统一的检查点加载接口，根据并行化后端选择相应的加载方式。
    目前只支持 DeepSpeed 后端。
    
    Args:
        model (nn.Module): 要加载检查点的模型
        optimizer (Optional[Optimizer]): 优化器（DeepSpeed 模式下会被忽略）
        device (Optional[Union[torch.device, str]]): 设备（DeepSpeed 模式下会被忽略）
        load_module_only (bool): 是否只加载模型参数，不加载优化器状态
                               - True: 只加载模型参数，适用于推理或微调
                               - False: 加载完整状态，适用于恢复训练
                               
    Raises:
        NotImplementedError: 如果使用了非 DeepSpeed 后端
        
    Note:
        - 目前只支持 DeepSpeed 后端的检查点加载
        - DeepSpeed 模式下，optimizer 和 device 参数会被忽略
        - 检查点的加载由 DeepSpeed 引擎自动处理设备分配和状态恢复
    """
    if TrainerTools().parallel.__class__.__name__ == 'DsParallel':
        # 使用 DeepSpeed 后端加载检查点
        load_ds_checkpoint(model, load_module_only=load_module_only)
    else:
        # 目前只支持 DeepSpeed，这个分支理论上不会执行
        raise NotImplementedError("Only DeepSpeed backend is supported for checkpoint loading")

    # DeepSpeed 的检查点加载已在上面完成
    # 不再支持非 DeepSpeed 的本地 checkpoint 文件加载


def load_checkpoint_for_eval(
        model: nn.Module,
        device: Optional[Union[torch.device, str]] = None
):
    """
    为评估模式加载检查点
    
    专门用于评估和推理的检查点加载接口。会将分布式检查点转换为
    适合单机推理的格式。
    
    Args:
        model (nn.Module): 要加载检查点的模型（普通 PyTorch 模型）
        device (Optional[Union[torch.device, str]]): 目标设备（DeepSpeed 模式下会被忽略）
        
    Raises:
        NotImplementedError: 如果使用了非 DeepSpeed 后端
        
    Note:
        - 目前只支持 DeepSpeed 后端
        - 该函数会将 ZeRO 分片检查点合并为完整的 FP32 状态字典
        - 适用于单 GPU 推理或评估场景
        - 模型应该是普通的 PyTorch 模型，而非 DeepSpeedEngine 实例
    """
    if TrainerTools().parallel.__class__.__name__ == 'DsParallel':
        # 使用 DeepSpeed 后端加载评估检查点
        load_ds_checkpoint_for_eval(model)
    else:
        # 目前只支持 DeepSpeed，这个分支理论上不会执行
        # 如果需要支持其他情况，应该在这里添加相应的加载逻辑
        raise NotImplementedError("Only DeepSpeed backend is supported for checkpoint loading")


def save_steps(global_steps: int, lr_scheduler: Optional[LRScheduler] = None):
    """
    保存训练步数和学习率调度器状态
    
    将当前的全局训练步数和学习率调度器状态保存到文件中，
    用于训练中断后的恢复。
    
    Args:
        global_steps (int): 当前的全局训练步数
        lr_scheduler (Optional[LRScheduler]): 学习率调度器实例
                                            如果提供，会保存其内部状态
                                            
    Environment Variables:
        LOG_DIR (str): 日志目录，默认为当前目录 './'
        
    Note:
        - 只有主进程会执行保存操作
        - 保存的文件名为 'steps.pt'
        - 包含全局步数和学习率调度器的完整状态
        - 使用 torch.save 进行序列化
    """
    # 只在主进程保存步数信息
    if TrainerTools().parallel.is_main_process:
        # 构造步数检查点文件路径
        steps_checkpoint_name = f"{os.environ.get('LOG_DIR', './')}steps.pt"
        
        # 构造检查点字典
        ckpt = {'global_steps': global_steps}
        
        # 如果提供了学习率调度器，添加其状态
        if lr_scheduler is not None:
            ckpt.update(lr_scheduler.get_ckpt_dict())
        
        # 保存检查点
        torch.save(ckpt, steps_checkpoint_name)


def load_steps() -> Optional[dict]:
    """
    加载训练步数和学习率调度器状态
    
    从文件中加载之前保存的训练步数和学习率调度器状态，
    用于恢复训练进度。
    
    Returns:
        Optional[dict]: 包含训练状态的字典，如果文件不存在则返回 None
                       字典包含以下键：
                       - 'global_steps': 全局训练步数
                       - 其他学习率调度器相关的状态键
                       
    Environment Variables:
        LOG_DIR (str): 日志目录，默认为当前目录 './'
        
    Note:
        - 如果步数检查点文件不存在，返回 None
        - 使用 torch.load 进行反序列化
        - 设置 weights_only=True 以提高安全性
    """
    # 构造步数检查点文件路径
    steps_checkpoint_name = f"{os.environ.get('LOG_DIR', './')}steps.pt"
    
    # 如果文件存在，则加载并返回
    if os.path.exists(steps_checkpoint_name):
        return torch.load(steps_checkpoint_name, weights_only=True)

    # 文件不存在，返回 None
    return None
