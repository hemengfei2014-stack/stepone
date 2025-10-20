"""
训练参数转换器模块

将训练配置转换为并行化、数据加载器和采样器所需的参数。
支持 DeepSpeed 配置的自动组装和优化器配置的集成。

主要功能：
1. 将 TrainConfig 转换为 parallel_kwargs、data_loader_kwargs、sampler_kwargs
2. 支持 DeepSpeed ZeRO 优化配置的自动组装
3. 支持混合精度训练配置（bf16/fp16）
4. 支持激活检查点配置
5. 支持优化器配置的自动集成
"""

from typing import Optional, Tuple, Dict, Any
import torch

from ..distributed.parallel import DsParallel
from .tools import TrainerTools
from ..core.train_configs import TrainConfigBase, DsZero2Config, DsZero3Config
from ..utils.utils import pretrain_collate_fn
from .log import log


class TrainArgsConverter:
    """训练参数转换器类"""
    
    @staticmethod
    def convert_train_args(train_config: TrainConfigBase) -> Tuple[dict, dict, dict]:
        """
        将 TrainConfig 转换为：
        - parallel_kwargs: 并行/分布式后端（尤其是 DeepSpeed）所需的关键字参数
        - data_loader_kwargs: 传给 DataLoader 的参数（batch、workers、shuffle 等）
        - sampler_kwargs: 采样器参数（是否打乱、是否丢弃最后一个不完整 batch）
        
        Args:
            train_config: 训练配置对象
            
        Returns:
            Tuple[parallel_kwargs, data_loader_kwargs, sampler_kwargs]
        """
        # 构建并行化参数
        parallel_kwargs = TrainArgsConverter._build_parallel_kwargs(train_config)
        
        # 构建数据加载器参数
        data_loader_kwargs = TrainArgsConverter._build_data_loader_kwargs(train_config)
        
        # 构建采样器参数
        sampler_kwargs = TrainArgsConverter._build_sampler_kwargs(train_config)
        
        return parallel_kwargs, data_loader_kwargs, sampler_kwargs
    
    @staticmethod
    def _build_parallel_kwargs(train_config: TrainConfigBase) -> Optional[Dict[str, Any]]:
        """构建并行化参数"""
        if not (TrainerTools().parallel.__class__.__name__ == 'DsParallel') or not train_config.ds_config:
            return None
        
        # 使用配置中的梯度累积步数（至少为 1）
        gas = max(1, int(train_config.gradient_accumulation_steps))
        parallel_kwargs = {
            'gradient_accumulation_steps': 1,
            'gradient_clipping': train_config.ds_config.gradient_clipping,
            'train_micro_batch_size_per_gpu': train_config.batch_size,
            'zero_allow_untested_optimizer':  True
        }
        
        # 添加优化器配置
        TrainArgsConverter._add_optimizer_config(parallel_kwargs, train_config, gas)
        
        # 添加 ZeRO 优化配置
        TrainArgsConverter._add_zero_optimization_config(parallel_kwargs, train_config)
        
        # 添加精度配置
        TrainArgsConverter._add_precision_config(parallel_kwargs, train_config)
        
        # 添加激活检查点配置
        TrainArgsConverter._add_activation_checkpointing_config(parallel_kwargs, train_config)
        
        return parallel_kwargs
    
    @staticmethod
    def _add_optimizer_config(parallel_kwargs: Dict[str, Any], train_config: TrainConfigBase, gas: int):
        """添加优化器配置（如果需要由DeepSpeed创建）"""
        optimizer_name = train_config.optim_config.optim_type.lower()
        if optimizer_name not in ['lion', 'adam', 'adamw']:
            return
        
        try:
            from ..optimization.optimizer_factory import OptimizerFactory
            
            # 使用共用函数确定DeepSpeed变体
            variant = OptimizerFactory.get_deepspeed_variant(train_config.ds_config)
            
            # 创建优化器配置
            optimizer_config = OptimizerFactory.create_deepspeed_config(
                optimizer_name=optimizer_name,
                learning_rate=train_config.optim_config.initial_lr,
                weight_decay=train_config.optim_config.weight_decay,
                variant=variant,
                micro_batch_size=train_config.batch_size,
                gradient_accumulation_steps=gas,
                gradient_clipping=train_config.ds_config.gradient_clipping
            )
            
            # 将优化器配置合并到parallel_kwargs中（包括 Muon）
            if 'optimizer' in optimizer_config:
                parallel_kwargs['optimizer'] = optimizer_config['optimizer']
                log(f"添加DeepSpeed优化器配置: {optimizer_name}")

            # 兼容其他可能的根级选项（如特殊优化器精度）
            if 'bfloat16_optimizer' in optimizer_config:
                parallel_kwargs['bfloat16_optimizer'] = optimizer_config['bfloat16_optimizer']
        
        except Exception as e:
            log(f"创建DeepSpeed优化器配置失败: {e}，将使用默认优化器")
    
    @staticmethod
    def _add_zero_optimization_config(parallel_kwargs: Dict[str, Any], train_config: TrainConfigBase):
        """添加 ZeRO 优化配置"""
        if not train_config.ds_config.zero_config:
            return
        
        zero_config = train_config.ds_config.zero_config
        zero_optimization: Dict[str, Any] = {'stage': zero_config.stage}
        
        # 根据配置动态注入可选字段（仅当不为 None 时设置，避免污染配置）
        optional_fields = [
            'allgather_partitions', 'allgather_bucket_size', 'overlap_comm',
            'reduce_scatter', 'reduce_bucket_size', 'contiguous_gradients'
        ]
        
        for field in optional_fields:
            value = getattr(zero_config, field, None)
            if value is not None:
                zero_optimization[field] = value
        
        # 添加 offload 配置
        TrainArgsConverter._add_offload_config(zero_optimization, zero_config)
        
        # 添加 Stage3 特定配置
        TrainArgsConverter._add_stage3_config(zero_optimization, zero_config)
        
        parallel_kwargs['zero_optimization'] = zero_optimization
    
    @staticmethod
    def _add_offload_config(zero_optimization: Dict[str, Any], zero_config):
        """添加 offload 配置"""
        if not isinstance(zero_config, (DsZero2Config, DsZero3Config)):
            return
        
        if zero_config.offload_optimizer is not None:
            zero_optimization['offload_optimizer'] = {
                "device": zero_config.offload_optimizer.device,
                "pin_memory": zero_config.offload_optimizer.pin_memory
            }
        
        if zero_config.offload_param is not None:
            zero_optimization['offload_param'] = {
                "device": zero_config.offload_param.device,
                "pin_memory": zero_config.offload_param.pin_memory
            }
    
    @staticmethod
    def _add_stage3_config(zero_optimization: Dict[str, Any], zero_config):
        """添加 Stage3 特定配置"""
        if not isinstance(zero_config, DsZero3Config):
            return
        
        stage3_fields = [
            'sub_group_size', 'stage3_prefetch_bucket_size', 
            'stage3_param_persistence_threshold', 'stage3_max_live_parameters',
            'stage3_max_reuse_distance', 'stage3_gather_16bit_weights_on_model_save'
        ]
        
        for field in stage3_fields:
            value = getattr(zero_config, field, None)
            if value is not None:
                zero_optimization[field] = value
    
    @staticmethod
    def _add_precision_config(parallel_kwargs: Dict[str, Any], train_config: TrainConfigBase):
        """添加精度配置：优先 bf16，其次 fp16"""
        # bf16 配置
        if (train_config.ds_config.bf16_config is not None and 
            train_config.ds_config.bf16_config.enabled):
            
            bf16_config = train_config.ds_config.bf16_config
            bf16 = {'enabled': bf16_config.enabled}
            
            # 如果设备不支持 bf16，给出警告
            if (bf16_config.enabled and 
                not (torch.cuda.is_available() and torch.cuda.is_bf16_supported())):
                if TrainerTools().parallel.is_main_process:
                    log('Warning: bf16 is enabled but current CUDA device does not support bf16; '
                        'consider disabling bf16 or switching to fp16.')
            
            parallel_kwargs['bf16'] = bf16
            
            # 记录 DeepSpeed 精度配置
            if TrainerTools().parallel.is_main_process:
                log(f"DeepSpeed precision config: bf16={bf16}")
        
        # fp16 配置
        elif train_config.ds_config.fp16_config:
            fp16_config = train_config.ds_config.fp16_config
            fp16 = {
                'enabled': fp16_config.enabled,
                'loss_scale': fp16_config.loss_scale,
                'loss_scale_window': fp16_config.loss_scale_window,
                'initial_scale_power': fp16_config.initial_scale_power,
                'hysteresis': fp16_config.hysteresis,
                'min_loss_scale': fp16_config.min_loss_scale
            }
            
            if fp16_config.fp16_opt_level is not None:
                fp16['fp16_opt_level'] = fp16_config.fp16_opt_level
            
            parallel_kwargs['fp16'] = fp16
            
            # 记录 DeepSpeed 精度配置
            if TrainerTools().parallel.is_main_process:
                log(f"DeepSpeed precision config: fp16={fp16}")
    
    @staticmethod
    def _add_activation_checkpointing_config(parallel_kwargs: Dict[str, Any], train_config: TrainConfigBase):
        """添加激活检查点配置"""
        if not train_config.ds_config.activation_checkpointing:
            return
        
        activation_checkpointing_config = train_config.ds_config.activation_checkpointing
        activation_checkpointing: Dict[str, Any] = {
            'partition_activations': activation_checkpointing_config.partition_activations,
            'cpu_checkpointing': activation_checkpointing_config.cpu_checkpointing,
            'contiguous_memory_optimization': activation_checkpointing_config.contiguous_memory_optimization,
            'synchronize_checkpoint_boundary': activation_checkpointing_config.synchronize_checkpoint_boundary,
            'profile': activation_checkpointing_config.profile
        }
        
        if activation_checkpointing_config.number_checkpoints is not None:
            activation_checkpointing['number_checkpoints'] = activation_checkpointing_config.number_checkpoints
        
        parallel_kwargs['activation_checkpointing'] = activation_checkpointing
    
    @staticmethod
    def _build_data_loader_kwargs(train_config: TrainConfigBase) -> Dict[str, Any]:
        """构建数据加载器参数"""
        dataloader_args = train_config.data_loader_config
        return {
            "batch_size": train_config.batch_size,
            "pin_memory": dataloader_args.data_loader_pin_memory,
            "collate_fn": pretrain_collate_fn,
            "num_workers": dataloader_args.data_loader_num_workers,
            "shuffle": dataloader_args.data_loader_shuffle,
            "drop_last": dataloader_args.data_loader_drop_last,
        }
    
    @staticmethod
    def _build_sampler_kwargs(train_config: TrainConfigBase) -> Dict[str, Any]:
        """构建采样器参数"""
        dataloader_args = train_config.data_loader_config
        return {
            "shuffle": dataloader_args.data_loader_shuffle,
            "drop_last": dataloader_args.data_loader_drop_last,
        }
