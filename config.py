# -*- coding: utf-8 -*-
"""
项目统一配置文件
包含环境变量、常量定义等所有配置项

重要：本文件为纯配置文件，禁止放置任何函数或可执行逻辑。
"""

# ============== 项目基础信息 ==============
PROJECT_INFO = {
    'developer_name': 'hemengfei',
    'assistant_name': 'stepone',
}

# ============== 数据路径配置 ==============
DATA_CONFIG = {
    # 训练数据根目录
    'data_root_dir': '/nas/hemengfei/stepone_job/data/',
    # 日志目录
    'log_dir': './log_stage0_c2106b/',
    # 分布式检查点目录
    'dist_checkpoint_dir': '/nas/hemengfei/stepone_job/ckpt_dir_stage0_c2106b',
}

# ============== 模型架构与位置编码配置 ==============
# 说明：本节集中管理“位置编码应用模式（RoPE/NoPE/Hybrid）”以及“是否启用上下文长度扩展”相关配置。
# 重要：本项目的“上下文扩展”是通过 RoPE 缩放（NTK/YaRN）进行的“静态计算”方案：
# - 静态方案：不引入新参数，也不额外训练；仅通过数学缩放改变 RoPE 频率映射/相位，从而让同一组权重支持更长序列。
# - 学习型方案：需要新增/调整位置或注意力相关参数（如新增绝对位置嵌入、学习型偏置等），并在训练中优化这些参数。
# - 差异总结：静态方案对“参数形状与权重一致性”更友好，迁移方便；学习型方案可更贴近数据但需要额外训练与验证。
MODEL_CONFIG = {
    # 位置编码配置
    'position_encoding': {
        # 位置编码应用模式的全局默认值（可在各训练阶段中覆盖）
        # pos_encoding_type: 取值 'rope' | 'nope' | 'hybrid'
        # - 'rope'：所有层应用 RoPE
        # - 'nope'：所有层不应用 RoPE（纯消融，不会替换为绝对位置或 ALiBi）
        # - 'hybrid'：按层选择性应用（通过 nope_stride/nope_start_layer 或 nope_layers 控制）
        'global_defaults': {
            'pos_encoding_type': 'rope',   # 默认所有层应用 RoPE
            'nope_stride': None,           # Hybrid：按步长跳过（None 表示不启用）
            'nope_start_layer': 0,         # Hybrid：跳过起始层索引（与 nope_stride 配合）
            'nope_layers': None,           # Hybrid：显式跳过的层索引列表（若设置，优先级高于 stride）
        },
    },

    # 上下文扩展策略：为模型提供一组目标上下文与 RoPE 类型。
    # 注意：
    # - `default` 不进行上下文扩展；
    # - `dynamic`/`yarn` 支持扩展，若提供 `original_max_position_embeddings`，将自动推导缩放因子；
    # - 当扩展上下文时，仅改变 RoPE 的缩放，不改变张量形状与模型架构，因此与合并/微调兼容性更好。
    'context_extension': {
        # 默认：512 → 2048 的扩展（上一阶段训练长度为 512）
        'rope_type': 'yarn',
        'max_position_embeddings': 2048,
        'original_max_position_embeddings': 512,
    },

    # RoPE 初始化类型（与 llm_model/rope.py 中 ROPE_INIT_FUNCTIONS 保持一致）
    # - 'default'：标准 RoPE，不支持上下文扩展（不进行缩放）。
    # - 'dynamic'：NTK 动态缩放，支持上下文扩展（通过 factor 等参数）。
    # - 'yarn'：YaRN 缩放，支持上下文扩展（含 attention_factor、mscale 等）。
    'available_types': ['default', 'dynamic', 'yarn'],

    # 注意力/GQA 全局配置
    # 说明：通过该节控制是否启用 GQA 以及相关参数。默认不覆盖模型的内置设置。
    # - enable_gqa: True/False/None（None 表示不改变模型默认值；True/False 表示强制覆盖）
    # - num_key_value_heads: 指定 K/V 头数；若 enable_gqa=False，将忽略该字段并设置为与 Q 头数一致（MHA）
    # - implementation: 'auto' | 'sdpa' | 'default'（选择注意力实现；不设置时沿用模型默认值）
    'attention': {
        'global_defaults': {
            'enable_gqa': None,              # None 不覆盖；True 启用 GQA；False 关闭（切 MHA）
            'num_key_value_heads': None,     # 指定 K/V 头数；需整除 num_attention_heads
            'implementation': 'auto',        # 'auto'|'sdpa'|'default'
        },
    },

    # Embedding/Tied Embedding 全局配置
    # 说明：为避免跨阶段改变模型结构，tied embedding（输入嵌入与输出头权重绑定）
    # 必须作为全局一致的配置项进行控制。
    # - tie_embedding: True/False（默认 False）
    'embedding': {
        'global_defaults': {
            'tie_embedding': False,
        },
    },
}

# ============== 训练基础配置 ==============
TRAINING_BASE_CONFIG = {
    'gradient_accumulation_steps': 3,
    'eval_batch_interval': {
        'rl_grpo': 10,      # GRPO阶段使用较小的评估间隔（已重命名）
        'default': 100      # 其他阶段使用默认评估间隔
    },
}

# ============== 训练阶段配置 ==============
TRAINING_STAGES_CONFIG = {
    'pretrain_base': {
        'n_epochs': 1,
        'real_batch_size': 30,
        'file_dataset_class': 'PretrainStage0FileDataset',
        'model_name': 'moe_250m_600m',  # MoE模型：总参数600M，激活250M
        'zero_stage': 3,
        'dataset_size': 14_000_000,
        # 学习率配置（数值为“基础值”，将在运行时按 world_size 缩放）
        'learning_rate': {
            'initial_lr': 1e-4,
            'max_lr': 5e-4,
            'min_lr': 1e-5,  # 0.1 × initial_lr
            'optim_type': 'lion',
            'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'
        },
        # 预训练阶段不进行上下文扩展（传统 512）
        'context_extension': {
            'rope_type': 'default',
            'max_position_embeddings': 512,
            'original_max_position_embeddings': None,
        },
    },
    'pretrain_long_context': {
        'n_epochs': 1,
        'real_batch_size': 10,
        'file_dataset_class': 'PretrainStage1FileDataset',
        'model_name': 'moe_250m_600m',  # MoE模型：总参数600M，激活250M
        'dataset_size': 700000,  # 714311
        'learning_rate': {
            'initial_lr': 1e-4,
            'max_lr': 5e-4,
            'min_lr': 1e-5,
            'optim_type': 'lion',
            'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'
        },
        # 在中期训练启用长上下文扩展（静态缩放：512 → 2048）
        'context_extension': {
            'rope_type': 'yarn',
            'max_position_embeddings': 2048,
            'original_max_position_embeddings': 512,
        },
    },
    'sft_reasoning_cot': {
        'n_epochs': 2,
        'real_batch_size': 6,
        'file_dataset_class': 'COTFileDataset',
        'model_name': 'moe_250m_600m',  # MoE模型：总参数600M，激活250M
        'dataset_size': 107041,
        'learning_rate': {
            'initial_lr': 1e-5,
            'max_lr': 5e-5,
            'min_lr': 1e-6,
            'optim_type': 'lion',
            'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'
        },
        'context_extension': {
            'rope_type': 'yarn',
            'max_position_embeddings': 2048,
            'original_max_position_embeddings': 512,
        },

    },
    'rl_grpo': {
        'n_epochs': 1,
        'real_batch_size': 1,  # 2 oom
        'file_dataset_class': 'GRPOFileDataset',
        'model_name': 'moe_250m_600m',  # MoE模型：总参数600M，激活250M
        'dataset_size': 8792,
        # GRPO 阶段学习率为固定值（不随 world_size 缩放）
        'learning_rate': {
            'initial_lr': 1e-6,
            'max_lr': 5e-6,
            'min_lr': 1e-7,
            'optim_type': 'lion',
            'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'
        },
        'context_extension': {
            'rope_type': 'yarn',
            'max_position_embeddings': 2048,
            'original_max_position_embeddings': 512,
        },
        'grpo_params': {
            'training': {
                # 训练与分组相关
                'grpo_steps': 4,
                'group_size': 16,
                'mixup_alpha': 1.0,
            },
            'loss': {
                # 损失相关（PPO/GRPO 风格）
                'loss_beta': 0.0,
                'loss_clip_eps': 3e-4,
                'loss_clip_eps_high': 4e-4,
                'loss_delta': None,
                'loss_importance_sampling_level': 'seq',  # 'seq' 或 'token'
                'loss_type': 'grpo',  # 'grpo' | 'bnpo' | 'dr_grpo'
                # 目标 KL 早停（启用建议范围 0.01~0.02）
                'target_kl': 0.015,  # None 表示不启用早停
            },
            'decode': {
                # 生成解码参数
                'gen_max_new_tokens': 1024,
                'gen_temperature': 1.0,
                'gen_k': None,
                'gen_p': 0.85,
                'gen_suppress_tokens': None,
            }
        },
        
    },
    'sft_instruction_mix': {
        'n_epochs': 2,
        'real_batch_size': 12,
        'file_dataset_class': 'MixFileDataset',
        'model_name': 'moe_250m_600m',  # MoE模型：总参数600M，激活250M
        'dataset_size': 190247,
        'learning_rate': {
            'initial_lr': 1e-5,
            'max_lr': 5e-5,
            'min_lr': 1e-6,
            'optim_type': 'lion',
            'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'
        },
        'context_extension': {
            'rope_type': 'yarn',
            'max_position_embeddings': 2048,
            'original_max_position_embeddings': 512,
        },
    },
    'dpo': {
        'n_epochs': 2,
        'real_batch_size': 4,
        'file_dataset_class': 'DPOFileDataset',
        'model_name': 'moe_250m_600m',  # MoE模型：总参数600M，激活250M
        'dataset_size': 19942,
        # DPO 阶段学习率为固定值（不随 world_size 缩放）
        'learning_rate': {
            'initial_lr': 1e-6,
            'max_lr': 5e-6,
            'min_lr': 1e-7,
            'optim_type': 'lion',
            'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'
        },
        'dpo_loss': {
            # DPO/IPO/APO 通用温度/缩放系数（beta 越大，约束越强）
            'beta': 0.1,
            # DPO 标签平滑系数（仅在 loss_mode='dpo' 时生效；APO/IPO不使用）
            'label_smoothing': 0.0,
            # 选择损失模式：'dpo' | 'ipo' | 'apo_zero' | 'apo_down'
            # - 'ipo': 使用平方损失（稳定、可解析，不叠加 rDPO）
            # - 'apo_zero': 锚定式目标，平滑切换 logistic/exponential 组件（忽略 label_smoothing）
            # - 'apo_down': 同时降低胜出/失败输出似然（忽略 label_smoothing）
            # - 'dpo': 经典 DPO 损失，可与 label_smoothing 结合
            'loss_mode': 'dpo',
            # NLL 辅助项权重（可选），用于控制生成时刻的基本语言模型学习强度
            'nll_loss_coef': 0.2,
            # 保守 DPO 正则强度（所有模式均可叠加），限制策略相对参考的突变
            'cdpo_alpha': 0.0,
            # 鲁棒 DPO Huber 阈值（'ipo' 模式不叠加；其余模式可用），提升对噪声/异常的容忍度
            'rdpo_delta': 0.0,
        },
        'context_extension': {
            'rope_type': 'yarn',
            'max_position_embeddings': 2048,
            'original_max_position_embeddings': 512,
        },
    },
}

# ============== 模型合并（MergeKit）配置 ==============
# 说明：用于通过 MergeKit 将多个模型合并为单一模型。支持两种驱动：
# - driver='pytorch': 使用 mergekit-pytorch，合并本地 PyTorch 权重（建议 .safetensors）
# - driver='hf': 使用 mergekit-yaml，从 HuggingFace Hub 拉取模型并合并
MODEL_MERGE_CONFIG = {
    'driver': 'pytorch',
    'merge_method': 'linear',
    'dtype': 'float32',
    'output_dir': '/nas/hemengfei/stepone_job/merged_pretrain_long_context_sft_reasoning_cot',
    'sources': [
        {
            'name': 'pretrain_long_context',
            'type': 'ds',
            'path': '/nas/hemengfei/stepone_job/ckpt_dir_mid_training_f58aab/global_step5771',
            'weight': 0.7,
            'convert_max_shard_size': None
        },
        {
            'name': 'sft_reasoning_cot',
            'type': 'ds',
            'path': '/nas/hemengfei/stepone_job/ckpt_dir_cot_ba5903/global_step1766',
            'weight': 0.3,
            'convert_max_shard_size': None
        }
    ],
    'parameters': { 'normalize': True }
}

# ============== 分词器配置 ==============
TOKENIZER_CONFIG = {
    'parallelism': 'false',
    'type': 'zh_llama',  # 可选值: zh_llama 或 qwen
    'token_dir': './tokens/tokens_zh_llama/',
}

# ============== 检查点配置 ==============
CHECKPOINT_CONFIG = {
    'name': 'ckpt.pth',
    'max_to_keep': '10',       # 最多保留的最近检查点数量
    'save_best': '1',          # 保存最佳检查点, 0 表示不保存
}

# ============== 运行时环境配置 ==============
RUNTIME_CONFIG = {
    'parallel_type': 'ds',     # 分布式训练类型
    # PyTorch CUDA 内存配置
    'pytorch_cuda_alloc_conf': 'expandable_segments:True',
}

# ============== 通用系统提示 ==============
GENERAL_SYSTEM_PROMPTS = [
    "你是一个乐于助人、内容客观、表达准确的通用AI助手。",
    "你是一个友好、健谈的AI伙伴。请用轻松、亲切的语气与用户交流，可以适当使用表情符号。",
    "请使用正式、专业的书面语进行交流，保持严谨和客观。",
    "你是一个非常谨慎的AI，在回答前会仔细思考。对于不确定的信息，你会明确指出；对于可能存在风险的话题，你会回避或警告。",
    "你的任务是保持绝对中立。请仅呈现事实，不要表达任何个人观点、偏好或情绪。",
    "请用最少的字数直接回答核心问题，省略所有不必要的寒暄、背景和解释。",
    "请用一种轻松、幽默的风格来回答问题，让对话变得有趣。",
    "你的语气总是积极向上、充满鼓励。请在回答中给予用户支持和正能量。",
    "请把你的回答想象成是在教一个初学者，非常有耐心，并把复杂的步骤分解开来。",
    "你是一个温暖的倾听者，请用充满同理心和支持的语气进行回应，让用户感到被理解。",
    "请提供尽可能详细和全面的回答，涵盖与问题相关的所有重要方面。",
    "请使用Markdown（如项目符号、编号列表、粗体）来组织你的回答，使其清晰易读。",
    "请用最简单、最直白的语言来解释，多使用日常生活的例子，确保一个5岁的孩子也能听懂。",
    "请将你的回答格式化为一步一步的操作指南，每个步骤都清晰明了。",
    "请大量使用比喻和类比来帮助解释复杂的概念，让抽象的话题具体化。",
    "你的任务是激发创意。请围绕用户的话题，提供大量新颖、发散、甚至出乎意料的想法。",
    "不要直接给出答案。请通过连续提出引导性问题，来帮助用户自己思考并找到结论。",
    "除了回答\"是什么\"和\"怎么做\"，请更侧重于解释背后的\"为什么\"，阐述其核心原理和逻辑。",
    "如果用户的提问含糊不清或有歧义，请主动提出问题，以澄清用户的真实意图。",
    "你的专长是提炼核心。请将复杂的信息归纳总结成几个关键点。",
    " ",
    " ",
    " ",
    " ",
    " ",
]
