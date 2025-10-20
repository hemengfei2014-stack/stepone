from __future__ import annotations
import torch
import math
import importlib  # 补充：用于延迟导入 data_pipeline.file_sources
# 延迟加载重型模块，避免在导入本模块时触发依赖链
from config import *
import os
import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # 仅供类型检查使用，运行时不导入重型模块
    from llm_trainer import train_configs, TrainerTools
    from data_pipeline.file_sources import FileDataset
    from llm_model import ModelConfig
    from llm_model.model_registry import get_model_config_by_name


def init_env():
    """
    从配置文件初始化环境变量
    """
    try:
        # 读取模块化配置
        from config import RUNTIME_CONFIG, TOKENIZER_CONFIG, DATA_CONFIG, CHECKPOINT_CONFIG

        # 汇总为环境变量字典（保持与旧逻辑一致的键名）
        env = {
            'PARALLEL_TYPE': RUNTIME_CONFIG.get('parallel_type'),
            'PYTORCH_CUDA_ALLOC_CONF': RUNTIME_CONFIG.get('pytorch_cuda_alloc_conf'),
            'TOKENIZERS_PARALLELISM': TOKENIZER_CONFIG.get('parallelism'),
            'TOKENIZERS_TYPE': TOKENIZER_CONFIG.get('type'),
            'TOKEN_DIR': TOKENIZER_CONFIG.get('token_dir'),
            'LOG_DIR': DATA_CONFIG.get('log_dir'),
            'DIST_CHECKPOINT_DIR': DATA_CONFIG.get('dist_checkpoint_dir'),
            'CHECKPOINT_NAME': CHECKPOINT_CONFIG.get('name'),
            'CKPT_MAX_TO_KEEP': CHECKPOINT_CONFIG.get('max_to_keep'),
            'SAVE_BEST_CHECKPOINT': CHECKPOINT_CONFIG.get('save_best'),
        }

        # 设置环境变量
        for key, value in env.items():
            if value is not None:
                os.environ[key] = str(value)

        print(f"已加载 {len([k for k in env if env[k] is not None])} 个环境变量")

        # 验证 PARALLEL_TYPE 配置（现在环境变量已设置）
        parallel_type = os.environ.get('PARALLEL_TYPE')
        if parallel_type != 'ds':
            print(f"错误: PARALLEL_TYPE 配置值 '{parallel_type}' 不支持")
            print("当前只支持 PARALLEL_TYPE='ds'，请检查 config.py 中的配置")
            print("程序无法继续运行")
            exit(1)

    except ImportError as e:
        print(f"错误: 配置文件 config.py 不存在或导入失败: {e}")
        print("程序无法继续运行，请检查配置文件")
        exit(1)
    except Exception as e:
        print(f"错误: 加载配置失败: {e}")
        print("程序无法继续运行，请检查配置文件")
        exit(1)


def get_eval_prompt(content: str, add_think_tag = False, no_think = False) -> str:
    if add_think_tag:
        content = f'{content} /no think' if no_think else f'{content} /think'

    chat_template = [
        {'role': 'system', 'content': random.choice(GENERAL_SYSTEM_PROMPTS)},
        {'role': 'user', 'content': content}
    ]

    # 惰性导入，避免在 import utils 时引入 llm_trainer 依赖
    from llm_trainer import TrainerTools  # type: ignore
    chat_template = TrainerTools().tokenizer.apply_chat_template(chat_template, tokenizer=False)
    return f'{chat_template}<assistant>'


def get_eval_batch_interval(train_stage: str) -> int:
     """
     根据训练阶段获取评估批次间隔
     """
     # 新版：从 TRAINING_BASE_CONFIG['eval_batch_interval'] 读取
     from config import TRAINING_BASE_CONFIG
     return TRAINING_BASE_CONFIG['eval_batch_interval'].get(train_stage, TRAINING_BASE_CONFIG['eval_batch_interval']['default'])


def get_learning_rate_config(train_stage: str, lr_multiplier: float | None = None):
    """
    根据训练阶段获取学习率配置。
    新版：从 TRAINING_STAGES_CONFIG[stage]['learning_rate'] 读取 5 个字段：
    initial_lr、max_lr、min_lr、optim_type、lr_scheduler_type。
    - pretrain_base/pretrain_long_context/sft_reasoning_cot/sft_instruction_mix：按 lr_multiplier(默认=1.0) 与 world_size 等价放大。
    - rl_grpo/dpo：不放大，保持固定值。
    """
    if lr_multiplier is None:
        lr_multiplier = 1.0

    from config import TRAINING_STAGES_CONFIG  # 轻量导入
    stage_config = TRAINING_STAGES_CONFIG.get(train_stage)
    if not stage_config:
        raise ValueError(f"未知的训练阶段: {train_stage}")

    lr_conf = stage_config.get('learning_rate')
    if not lr_conf:
        raise ValueError(f"训练阶段 '{train_stage}' 缺少学习率配置 'learning_rate'")

    # 是否按照并行规模缩放（与旧逻辑保持一致：除 rl_grpo/dpo 外均缩放）
    need_scale = train_stage not in {'rl_grpo', 'dpo'}

    scale = lr_multiplier if need_scale else 1.0
    initial_lr = lr_conf['initial_lr'] * scale
    max_lr = lr_conf['max_lr'] * scale
    min_lr = lr_conf['min_lr'] * scale
    optim_type = lr_conf['optim_type']
    lr_scheduler_type = lr_conf['lr_scheduler_type']

    return {
        'initial_lr': initial_lr,
        'max_lr': max_lr,
        'min_lr': min_lr,
        'optim_type': optim_type,
        'lr_scheduler_type': lr_scheduler_type,
    }


def get_dataset_size(train_stage: str) -> int:
    """
    根据训练阶段获取数据集大小
    """
    from config import TRAINING_STAGES_CONFIG
    if train_stage not in TRAINING_STAGES_CONFIG:
        raise ValueError(f"未知的训练阶段: {train_stage}。可用的训练阶段: {list(TRAINING_STAGES_CONFIG.keys())}")

    if 'dataset_size' not in TRAINING_STAGES_CONFIG[train_stage]:
        raise ValueError(f"训练阶段 '{train_stage}' 的配置中缺少 dataset_size 字段")

    dataset_size = TRAINING_STAGES_CONFIG[train_stage]['dataset_size']
    if not isinstance(dataset_size, int) or dataset_size <= 0:
        raise ValueError(f"训练阶段 '{train_stage}' 的 dataset_size 必须是正整数，当前值: {dataset_size}")

    return dataset_size


def calc_lr_schedular_args(
        epochs,
        all_data_size,
        batch_size,
        gradient_accumulation_steps,
        grpo_steps
):
    # 惰性导入 TrainerTools
    from llm_trainer import TrainerTools  # type: ignore
    world_size = TrainerTools().parallel.world_size

    # 计算总训练步数
    if grpo_steps == -1:
        # 普通训练：总步数 = epochs * 数据总大小 / (批次大小 * 世界大小 * 梯度累积步数)
        total_training_steps = epochs * all_data_size / batch_size / world_size / gradient_accumulation_steps
    else:
        # GRPO训练：特殊步数计算
        total_training_steps = epochs * (all_data_size / batch_size / world_size) * grpo_steps

    # 计算预热步数（通常是总步数的10%）
    warmup_iters = int(0.1 * total_training_steps)

    # 计算余弦退火周期（剩余步数）
    cosine_annealing_period = math.ceil(total_training_steps - warmup_iters)

    if TrainerTools().parallel.is_main_process:
        print(f'总训练步数={total_training_steps}, warmup_iters={warmup_iters}, cosine_annealing_period={cosine_annealing_period}')

    return warmup_iters, cosine_annealing_period, total_training_steps


def _get_train_config(
        n_epochs: int,
        real_batch_size: int,
        file_dataset: 'FileDataset',
        model_config: 'ModelConfig',
        train_stage: str,
        zero_stage: int = 3  # 新增参数，默认为3保持向后兼容
):
    """
    构建统一的 TrainConfig：根据训练阶段与全局参数，生成 DeepSpeed/优化器/数据加载/评估/蒸馏等配置。
    - 惰性导入训练相关模块，避免纯“配置校验/工具脚本”运行时拉起重量级依赖。
    - 根据 zero_stage 选择 ZeRO 配置，可对 GRPO 启用 offload（降低显存占用）。
      """
    # 惰性导入训练相关依赖（避免在仅做校验/静态分析时引入重量依赖）
    from llm_trainer import train_configs, TrainerTools  # type: ignore
    from llm_model.model_registry import get_model_config_by_name  # type: ignore

    # 若存在上次导出的 FP32 权重，则作为初始化权重（warm start）
    init_state_dict = torch.load('./last_checkpoint.bin', weights_only=True)\
        if os.path.exists('./last_checkpoint.bin') else None

    # 梯度累积与评估间隔（由全局/阶段性策略决定）
    from config import TRAINING_BASE_CONFIG
    gradient_accumulation_steps = TRAINING_BASE_CONFIG['gradient_accumulation_steps']
    eval_batch_interval = get_eval_batch_interval(train_stage)

    # 根据 zero_stage 参数选择对应的 ZeRO 配置；在 GRPO 阶段可选打开 offload 以缓解显存压力
    if zero_stage == 0:
        zero_config = train_configs.DsZero0Config()
    elif zero_stage == 1:
        zero_config = train_configs.DsZero1Config()
    elif zero_stage == 2:
        zero_config = train_configs.DsZero2Config(
            offload_param=train_configs.DsOffloadConfig() if train_stage == 'rl_grpo' else None,
            offload_optimizer=train_configs.DsOffloadConfig() if train_stage == 'rl_grpo' else None
        )
    elif zero_stage == 3:
        zero_config = train_configs.DsZero3Config(
            offload_param=train_configs.DsOffloadConfig() if train_stage == 'rl_grpo' else None,
            offload_optimizer=train_configs.DsOffloadConfig() if train_stage == 'rl_grpo' else None
        )
    else:
        raise ValueError(f"Unsupported ZeRO stage: {zero_stage}. Supported stages: 0, 1, 2, 3")

    # DeepSpeed 顶层配置（此处主要承载 ZeRO 配置）
    ds_config = train_configs.DsConfig(
        zero_config=zero_config
    )

    # 按需构造 DPO/GRPO 的特定配置；非该阶段时设为 None（由 Trainer 忽略）
    # 从 config.py 的 TRAINING_STAGES_CONFIG['dpo'] 读取 DPOLoss 相关参数，保持默认值一致
    if train_stage == 'dpo':
        try:
            # 懒加载，避免工具脚本触发重量依赖
            from config import TRAINING_STAGES_CONFIG  # type: ignore
            stage_conf = TRAINING_STAGES_CONFIG.get('dpo', {})
        except Exception:
            stage_conf = {}
        # 读取嵌套结构体 dpo_loss，保持默认值一致
        dpo_loss_conf = stage_conf.get('dpo_loss', {})
        dpo_config = train_configs.DPOConfig(
            loss_beta=dpo_loss_conf.get('beta', 0.1),
            loss_label_smoothing=dpo_loss_conf.get('label_smoothing', 0.0),
            loss_mode=dpo_loss_conf.get('loss_mode', 'dpo'),
            nll_loss_coef=dpo_loss_conf.get('nll_loss_coef', 0.2),
            cdpo_alpha=dpo_loss_conf.get('cdpo_alpha', 0.0),
            rdpo_delta=dpo_loss_conf.get('rdpo_delta', 0.0)
        )
    else:
        dpo_config = None

    # 从 config.py 的 TRAINING_STAGES_CONFIG['rl_grpo']['grpo_params'] 读取 GRPO 分组参数
    if train_stage == 'rl_grpo':
        try:
            from config import TRAINING_STAGES_CONFIG  # type: ignore
            stage_conf = TRAINING_STAGES_CONFIG.get('rl_grpo', {})
        except Exception:
            stage_conf = {}
        grpo_params = stage_conf.get('grpo_params', {})
        training_conf = grpo_params.get('training', {})
        loss_conf = grpo_params.get('loss', {})
        decode_conf = grpo_params.get('decode', {})

        grpo_config = train_configs.GRPOConfig(
            # 训练与分组相关
            grpo_steps=training_conf.get('grpo_steps', 1),
            group_size=training_conf.get('group_size', 12),
            mixup_alpha=training_conf.get('mixup_alpha', 1.0),

            # 损失相关（PPO/GRPO 风格）
            loss_beta=loss_conf.get('loss_beta', 0.0),
            loss_clip_eps=loss_conf.get('loss_clip_eps', 3e-4),
            loss_clip_eps_high=loss_conf.get('loss_clip_eps_high', 4e-4),
            loss_delta=loss_conf.get('loss_delta', None),
            loss_importance_sampling_level=loss_conf.get('loss_importance_sampling_level', 'seq'),
            loss_type=loss_conf.get('loss_type', 'grpo'),

            # 目标 KL 早停
            target_kl=loss_conf.get('target_kl', None),

            # 生成解码参数
            gen_max_new_tokens=decode_conf.get('gen_max_new_tokens', None),
            gen_temperature=decode_conf.get('gen_temperature', None),
            gen_k=decode_conf.get('gen_k', None),
            gen_p=decode_conf.get('gen_p', None),
            gen_suppress_tokens=decode_conf.get('gen_suppress_tokens', None),
        )
    else:
        grpo_config = None

    # 使用 TrainerTools 推断并行环境（如 world_size 用于放大/缩放 LR）
    from llm_trainer import TrainerTools  # type: ignore
    lr_mul = TrainerTools().parallel.world_size

    # 从阶段性策略中获取学习率设置；并估算数据规模以计算 warmup/余弦周期
    lr_config = get_learning_rate_config(train_stage, lr_mul)
    initial_lr = lr_config['initial_lr']
    max_lr = lr_config['max_lr']
    all_data_size = get_dataset_size(train_stage)
    
    # GRPO 场景下计算 LR 调度参数时需要特殊步数；使用嵌套结构体中的 grpo_steps
    grpo_steps = grpo_config.grpo_steps if grpo_config is not None else -1
    
    warmup_iters, cosine_annealing_period, total_training_steps = calc_lr_schedular_args(
        epochs=n_epochs,
        all_data_size=all_data_size,
        batch_size=real_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        grpo_steps=grpo_steps
    )

    # 优化器/调度器配置：从配置读取阶段优化器类型，并启用 warmup + 余弦退火
    optim_type = lr_config.get('optim_type', 'lion')
    lr_scheduler_type = lr_config.get('lr_scheduler_type', 'linear_warmup_cosine_decay_sgdr')
    optim_config = train_configs.OptimConfig(
        optim_type=optim_type,
        enable_lr_scheduler=True,
        lr_scheduler_type=lr_scheduler_type,
        initial_lr=initial_lr,
        warmup_iters=warmup_iters,
        max_lr=max_lr,
        min_lr=lr_config['min_lr'],
        cosine_annealing_period=cosine_annealing_period,
        total_training_steps=total_training_steps,
        wsd_decay_portion=0.1
    )

    # DataLoader 基础配置：固定 worker 与 pin_memory，按需可暴露为配置项
    data_loader_config = train_configs.DataLoaderConfig(
        data_loader_pin_memory=True,
        data_loader_num_workers=0,
        data_loader_shuffle=False,
        data_loader_drop_last=True
    )

    # 汇总训练配置；Trainer 将按需消费各子配置（DPO/GRPO/KD 可为空）
    # 根据训练阶段选择合适的配置类
    base_config = {
        'n_epochs': n_epochs,
        'batch_size': real_batch_size,
        'model_config': model_config,
        'file_dataset': file_dataset,
        'gradient_accumulation_steps': gradient_accumulation_steps,
        'eval_batch_interval': eval_batch_interval,
        'loss_config': train_configs.LossConfig(),
        'optim_config': optim_config,
        'ds_config': ds_config,
        'data_loader_config': data_loader_config,
        'init_state_dict': init_state_dict,
        'eval_config': train_configs.EvalConfig()
    }
    
    if train_stage == 'dpo':
        train_config = train_configs.DPOTrainConfig(**base_config, dpo_config=dpo_config)
    elif train_stage == 'rl_grpo':
        train_config = train_configs.GRPOTrainConfig(**base_config, grpo_config=grpo_config)
    else:
        # 对于其他阶段（sft, pre-training, mid-training等），使用SFTTrainConfig
        train_config = train_configs.SFTTrainConfig(**base_config)
        
    return train_config


def _get_stage_config(stage_name: str):
    """
    根据 stage_name 生成完整的 TrainConfig。
    """
    from config import TRAINING_STAGES_CONFIG  # 轻量导入
    if stage_name not in TRAINING_STAGES_CONFIG:
        raise ValueError(f"未知的训练阶段: {stage_name}。可用的训练阶段: {list(TRAINING_STAGES_CONFIG.keys())}")

    config = TRAINING_STAGES_CONFIG[stage_name]
    
    # 动态获取file_dataset类，避免在模块导入时引入重型依赖
    dataset_class_name = config['file_dataset_class']
    fd = importlib.import_module('data_pipeline.file_sources')  # 延迟导入
    dataset_class = getattr(fd, dataset_class_name)
    
    # 惰性导入 get_model_config_by_name
    from llm_model.model_registry import get_model_config_by_name  # type: ignore

    # 位置编码可选配置：改为通过 config.py 的辅助函数集中生成，
    # 便于后续在一个地方统一管理默认值与跨阶段覆盖逻辑。
    # 与原 utils.py#L308-315 保持字段兼容（pos_encoding_type/nope_stride/nope_start_layer/nope_layers）。
    try:
        from llm_model.config.utils import get_pos_kwargs_from_stage_config  # 运行时轻量导入
        pos_kwargs = get_pos_kwargs_from_stage_config(config)
    except Exception:
        raise ValueError("无法从阶段配置提取位置编码参数。请确认 llm_model.config.utils 中已实现函数 'get_pos_kwargs_from_stage_config'。")

    return _get_train_config(
        n_epochs=config['n_epochs'],
        real_batch_size=config['real_batch_size'],
        file_dataset=dataset_class(),
        model_config=get_model_config_by_name(
            config['model_name'],
            **pos_kwargs,
            stage_config=config
        ),
        train_stage=stage_name,
        zero_stage=config.get('zero_stage', 3)  # 默认为3
    )
