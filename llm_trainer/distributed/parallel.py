"""
分布式训练并行处理模块

该模块提供了分布式训练的抽象基类和具体实现：
- Parallel: 抽象基类，定义了分布式训练的通用接口
- DsParallel: DeepSpeed分布式训练的具体实现

主要功能：
1. 分布式环境初始化和管理
2. 模型和优化器的分布式包装
3. 数据加载器的分布式采样
4. 设备管理和同步操作
"""

import os
from typing import Optional, Tuple
from abc import ABC, abstractmethod

import torch
from torch import nn
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from ..infrastructure.log import log

# 尝试导入DeepSpeed，如果导入失败则忽略
try:
    import deepspeed
except ImportError:
    deepspeed = None


class Parallel(ABC):
    """
    分布式训练并行处理的抽象基类

    注意：此项目仅支持 DeepSpeed 并行训练，其他并行框架已被移除。
    该类定义了分布式训练的通用接口，包括：
    - 分布式环境的初始化和管理
    - 模型和优化器的处理
    - 数据加载器的分布式采样
    - 设备管理和同步操作

    子类需要实现process方法来提供具体的分布式训练实现
    """
    
    def __init__(
            self,
            init_process_group: bool = True,
            use_parallel: bool = True,
            use_compile: bool = False
    ):
        """
        初始化并行处理器
        
        Args:
            init_process_group: 是否初始化分布式进程组
            use_parallel: 是否使用并行训练
            use_compile: 是否使用torch.compile优化
        """
        self._initialize(init_process_group, use_parallel, use_compile)

    def _initialize(
            self,
            init_process_group: bool,
            use_parallel: bool,
            use_compile: bool
    ):
        """
        内部初始化方法，设置分布式训练环境
        
        Args:
            init_process_group: 是否初始化分布式进程组
            use_parallel: 是否使用并行训练
            use_compile: 是否使用torch.compile优化
        """
        # 从环境变量获取分布式训练的rank信息
        self._global_rank: int = int(os.environ.get('RANK', -1))
        self._local_rank: int = int(os.environ.get('LOCAL_RANK', -1))
        
        # 只有在设置了RANK环境变量且use_parallel为True时才启用并行训练
        self._use_parallel: bool = use_parallel and self._global_rank != -1
        self._use_compile = use_compile

        # 分布式数据采样器，用于数据加载器
        self._sampler: Optional[DistributedSampler] = None

        # 模型实例存储
        self.model: Optional[nn.Module] = None  # 包装后的模型
        self.raw_model: Optional[nn.Module] = None  # 原始模型

        # 如果启用编译优化，设置矩阵乘法精度
        if use_compile:
            torch.set_float32_matmul_precision('high')

        if self._use_parallel:
            # 初始化分布式进程组
            if init_process_group:
                dist.init_process_group(backend='nccl')

            # 设置CUDA设备
            self.device: str = f'cuda:{self._local_rank}'
            self.device_type: str = 'cuda'

            torch.cuda.set_device(self.device)

            log(f'global_rank:{self._global_rank},local_rank:{self._local_rank}, world_size:{self.world_size}')
        else:
            # 非并行模式下的设备选择优先级：CUDA > MPS > CPU
            device = "cpu"
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"

            self.device: str = device
            self.device_type: str = device


    @abstractmethod
    def process(
            self,
            model: nn.Module,
            optimizer: torch.optim.Optimizer,
            kwargs: Optional[dict] = None,
            save_instance: bool = True
    ) -> Tuple[nn.Module, torch.optim.Optimizer]:
        """
        处理模型和优化器的抽象方法
        
        子类必须实现此方法来提供具体的分布式训练包装逻辑
        
        Args:
            model: 要处理的PyTorch模型
            optimizer: 要处理的优化器
            kwargs: 额外的配置参数，具体内容由子类定义
            save_instance: 是否保存模型实例到self.model和self.raw_model
            
        Returns:
            Tuple[nn.Module, torch.optim.Optimizer]: 处理后的模型和优化器
        """
        ...

    def process_dataloader(
            self,
            dataset: Dataset,
            data_loader_kwargs: dict,
            sampler_kwargs: Optional[dict]=None
    ) -> DataLoader:
        """
        处理数据加载器，为分布式训练添加分布式采样器
        
        Args:
            dataset: PyTorch数据集
            data_loader_kwargs: DataLoader的参数字典，包含：
                - "batch_size": int, 批次大小
                - "pin_memory": bool, 是否将数据固定到内存
                - "collate_fn": 数据整理函数
                - "num_workers": int, 数据加载的工作进程数
                - "shuffle": bool, 是否打乱数据（在分布式模式下会被忽略）
                - "drop_last": bool, 是否丢弃最后一个不完整的批次
            sampler_kwargs: DistributedSampler的参数字典，包含：
                - "shuffle": bool, 是否打乱数据
                - "drop_last": bool, 是否丢弃最后一个不完整的批次
                
        Returns:
            DataLoader: 配置好的数据加载器
        """
        if self._use_parallel:
            # 在分布式模式下使用DistributedSampler确保每个进程处理不同的数据子集
            self._sampler = DistributedSampler(dataset=dataset, **sampler_kwargs)
            return DataLoader(dataset=dataset, sampler=self._sampler, **data_loader_kwargs)

        # 非分布式模式下直接使用普通的DataLoader
        return DataLoader(dataset=dataset, **data_loader_kwargs)

    def on_epoch_start(self, epoch):
        """
        在每个训练轮次开始时调用
        
        在分布式训练中，需要为DistributedSampler设置当前轮次，
        以确保每个轮次的数据打乱方式不同
        
        Args:
            epoch: 当前训练轮次
        """
        if self._sampler:
            self._sampler.set_epoch(epoch)

    def on_epoch_end(self, epoch):
        """
        在每个训练轮次结束时调用
        
        Args:
            epoch: 当前训练轮次
        """
        ...

    def synchronize(self):
        """
        同步所有CUDA操作
        
        在分布式训练中，确保当前设备上的所有CUDA操作完成
        """
        if self._use_parallel:
            torch.cuda.synchronize(device=self.device)

    def destroy(self):
        """
        销毁分布式进程组
        
        在训练结束时调用，清理分布式训练资源
        """
        if self._use_parallel:
            dist.destroy_process_group()

    # def reduce_loss(self, avg_loss: torch.Tensor, loss: torch.Tensor, batch) -> torch.Tensor:
    #     if self._use_parallel:
    #         world_size = dist.get_world_size()
    #         if world_size < 2:
    #             return loss.detach()
    #
    #         torch.distributed.all_reduce(loss)
    #         # 整个训练过程的滑动损失均值=在历史平均损失的基础上，加上最新损失再求平均
    #         avg_loss = (avg_loss * batch + loss.detach()) / (batch + 1)
    #         return avg_loss
    #
    #     return loss.detach()

    @property
    def parallel_train(self) -> bool:
        """
        返回是否启用了并行训练
        
        Returns:
            bool: True表示启用了分布式并行训练，False表示单机训练
        """
        return self._use_parallel

    @property
    def is_main_process(self) -> bool:
        """
        判断当前进程是否为主进程
        
        在分布式训练中，通常只有主进程（rank=0）负责日志记录、模型保存等操作
        
        Returns:
            bool: True表示是主进程，False表示是工作进程
        """
        if self._use_parallel:
            return self._global_rank == 0

        return True

    @property
    def world_size(self) -> int:
        """
        返回分布式训练的总进程数
        
        Returns:
            int: 分布式训练的总进程数，单机训练时返回1
        """
        if self._use_parallel:
            return dist.get_world_size()
        return 1

    def wait(self, msg=None):
        """
        等待所有进程到达此同步点
        
        在分布式训练中使用barrier同步所有进程，确保所有进程都执行到相同的位置
        
        Args:
            msg: 可选的等待消息，用于日志记录
        """
        if self.world_size == 1:
            return

        msg = f' for {msg}' if msg else ''
        log(f'wait at {self.device}{msg}')
        dist.barrier()
        log(f'continue at {self.device}{msg}')


class DsParallel(Parallel):
    """
    基于DeepSpeed的分布式训练并行处理实现
    
    该类继承自Parallel抽象基类，提供了DeepSpeed分布式训练的具体实现。
    DeepSpeed是微软开发的深度学习优化库，支持：
    - ZeRO优化器状态分片
    - 梯度累积和混合精度训练
    - 模型并行和流水线并行
    - 内存优化和大模型训练支持
    """
    
    def __init__(self):
        """
        初始化DeepSpeed并行处理器
        
        使用DeepSpeed初始化分布式环境，然后调用父类初始化方法
        注意：DeepSpeed会自行管理分布式进程组，所以设置init_process_group=False
        """
        if deepspeed is None:
            raise ImportError("DeepSpeed is not installed. Please install it with: pip install deepspeed")
            
        # DeepSpeed自行初始化分布式环境
        deepspeed.init_distributed(dist_backend='nccl')
        
        # 调用父类初始化，但不让父类初始化进程组
        super().__init__(init_process_group=False)

    def process(
            self,
            model: nn.Module,
            optimizer: torch.optim.Optimizer,
            kwargs: Optional[dict] = None,
            save_instance: bool = True
    ) -> Tuple[nn.Module, torch.optim.Optimizer]:
        """
        使用DeepSpeed处理模型和优化器
        
        将普通的PyTorch模型和优化器包装为DeepSpeed引擎，
        启用ZeRO优化、混合精度训练等DeepSpeed特性
        
        Args:
            model: 要处理的PyTorch模型
            optimizer: 要处理的优化器（可能是占位符，实际优化器由DeepSpeed配置创建）
            kwargs: DeepSpeed配置参数字典，包含：
                - ZeRO配置（optimizer、gradient、parameter分片）
                - 混合精度配置
                - 梯度累积配置
                - 学习率调度器配置等
                - optimizer配置（如果配置中包含optimizer字段，将使用配置创建优化器）
                详细配置请参考DeepSpeed官方文档
            save_instance: 是否保存模型实例到self.model和self.raw_model
            
        Returns:
            Tuple[nn.Module, torch.optim.Optimizer]: DeepSpeed包装后的模型引擎和优化器
        """
        if save_instance:
            # 保存原始模型引用
            self.raw_model = model

        # 检查配置中是否包含优化器定义
        config_params = kwargs or {}
        optimizer_to_use = optimizer
        
        # 如果配置中定义了优化器，则传递None让DeepSpeed创建
        if 'optimizer' in config_params:
            log(f"检测到DeepSpeed配置中的优化器定义: {config_params['optimizer']['type']}")
            optimizer_to_use = None

        # 使用DeepSpeed初始化模型引擎
        # deepspeed.initialize返回：(model_engine, optimizer, dataloader, lr_scheduler)
        model_engine, optimizer_engine, _, lr_scheduler = deepspeed.initialize(
            model=model,
            optimizer=optimizer_to_use,
            dist_init_required=False,  # 已经在__init__中初始化了
            config_params=config_params  # DeepSpeed配置参数
        )

        # 在主进程打印 DeepSpeed 详细配置与状态（对齐历史日志风格），并路由到 run.log
        try:
            if self.is_main_process:
                from ..infrastructure.log import get_log_dir
                log_dir = get_log_dir()

                # 1) 统一的配置摘要（与 Trainer 的开场摘要互补）
                try:
                    world_size = self.world_size
                    gas = int(config_params.get('gradient_accumulation_steps', 1))
                    micro_bs = int(config_params.get('train_micro_batch_size_per_gpu', config_params.get('train_batch_size', 1)))
                    eff_global_bs = micro_bs * gas * max(1, world_size)
                    zero_cfg = config_params.get('zero_optimization', {}) or {}
                    zero_stage = zero_cfg.get('stage', None)
                    bf16_enabled = bool(config_params.get('bf16', {}).get('enabled', False))
                    fp16_enabled = bool(config_params.get('fp16', {}).get('enabled', False))
                    precision = 'bf16' if bf16_enabled else ('fp16' if fp16_enabled else 'fp32')

                    log(f"[DeepSpeed] Engine Summary: zero_stage={zero_stage}, micro_batch={micro_bs}, gradient_accumulation_steps={gas}, world_size={world_size}, effective_global_batch={eff_global_bs}")
                    log(f"[DeepSpeed] Precision: {precision}")
                    log(f"[DeepSpeed] zero_allow_untested_optimizer={bool(config_params.get('zero_allow_untested_optimizer', False))}")
                except Exception:
                    pass

                # 2) DeepSpeed 引擎配置详情与内存使用
                try:
                    from deepspeed.utils.logging import see_memory_usage
                    try:
                        model_engine.config.print()
                    except Exception:
                        pass
                    try:
                        see_memory_usage("After initializing ZeRO optimizer")
                    except Exception:
                        pass
                except Exception:
                    pass

                # 3) 优化器与调度器信息（以最终对象为准）
                try:
                    final_optim_name = optimizer_engine.__class__.__name__ if optimizer_engine is not None else 'None'
                    lr_sched_name = lr_scheduler.__class__.__name__ if lr_scheduler is not None else 'None'
                    log(f"[DeepSpeed] Final Optimizer = {final_optim_name}")
                    log(f"[DeepSpeed] LR Scheduler = {lr_sched_name}")
                except Exception:
                    pass

                # 4) 运行时 ZeRO 阶段确认：以引擎的 zero_optimization_stage 为准
                try:
                    runtime_zero = None
                    if hasattr(model_engine, 'zero_optimization_stage'):
                        runtime_zero = model_engine.zero_optimization_stage()
                    log(f"[DeepSpeed] ZeRO Stage runtime={runtime_zero}, configured={zero_stage}")
                except Exception:
                    pass
        except Exception:
            # 任何日志相关异常均不应中断训练流程
            pass

        if save_instance:
            # 保存DeepSpeed包装后的模型引擎
            self.model = model_engine

        return model_engine, optimizer_engine

    def synchronize(self):
        """
        同步操作
        
        DeepSpeed引擎通常自行管理同步，这里保持空实现
        如果需要额外的同步操作，可以在此处添加
        """
        pass

    def destroy(self):
        """
        销毁DeepSpeed分布式环境
        
        DeepSpeed通常自行管理资源清理，这里保持空实现
        如果需要额外的清理操作，可以在此处添加
        """
        pass
