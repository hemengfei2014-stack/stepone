# 配置系统说明

StepOne 使用 `config.py` 作为统一配置文件，集中管理所有训练相关的配置参数。本文档详细解释配置系统的结构和各个配置项的含义。

## 配置文件结构

`config.py` 采用分层配置结构，主要包含以下配置节：

```python
# 项目基础信息
PROJECT_INFO = {...}

# 数据路径配置
DATA_CONFIG = {...}

# 模型架构与位置编码配置
MODEL_CONFIG = {...}

# 训练基础配置
TRAINING_BASE_CONFIG = {...}

# 训练阶段配置
TRAINING_STAGES_CONFIG = {...}

# 模型合并配置
MODEL_MERGE_CONFIG = {...}

# 分词器配置
TOKENIZER_CONFIG = {...}

# 检查点配置
CHECKPOINT_CONFIG = {...}

# 运行时环境配置
RUNTIME_CONFIG = {...}

# 系统提示词
GENERAL_SYSTEM_PROMPTS = [...]
```

## 详细配置说明

### 1. 数据路径配置 (DATA_CONFIG)

```python
DATA_CONFIG = {
    'data_root_dir': '/nas/hemengfei/stepone_job/data/',  # 训练数据根目录
    'log_dir': './log_stage0_c2106b/',                   # 日志目录
    'dist_checkpoint_dir': '/nas/hemengfei/stepone_job/ckpt_dir_stage0_c2106b',  # 分布式检查点目录
}
```

**配置项说明**：
- `data_root_dir`：存放训练数据的根目录，所有数据集文件都应位于此目录下
- `log_dir`：训练日志输出目录，所有训练过程日志都会写入此目录的 `run.log` 文件
- `dist_checkpoint_dir`：DeepSpeed 分布式检查点的保存目录，包含各训练阶段的检查点

**使用建议**：
- 确保目录路径具有读写权限
- 建议为不同的训练阶段使用不同的目录
- 磁盘空间要足够大，检查点文件可能占用大量空间

### 2. 模型架构配置 (MODEL_CONFIG)

#### 2.1 位置编码配置

```python
'position_encoding': {
    'global_defaults': {
        'pos_encoding_type': 'rope',   # 位置编码应用模式
        'nope_stride': None,           # Hybrid模式下的跳过步长
        'nope_start_layer': 0,         # Hybrid模式下的起始层
        'nope_layers': None,           # Hybrid模式下显式跳过的层列表
    },
}
```

**pos_encoding_type 选项**：
- `'rope'`：所有层应用 RoPE 位置编码（默认）
- `'nope'`：所有层不应用位置编码（消融实验）
- `'hybrid'`：按层选择性应用，通过 `nope_stride` 或 `nope_layers` 控制

#### 2.2 上下文扩展配置

```python
'context_extension': {
    'rope_type': 'yarn',                          # RoPE 类型
    'max_position_embeddings': 2048,             # 目标上下文长度
    'original_max_position_embeddings': 512,      # 原始训练长度
},
```

**rope_type 选项**：
- `'default'`：标准 RoPE，不支持上下文扩展
- `'dynamic'`：NTK 动态缩放，支持上下文扩展
- `'yarn'`：YaRN 缩放，支持上下文扩展（推荐）

**扩展机制**：
- 静态扩展：通过数学缩放改变 RoPE 频率映射，无需新增参数
- 兼容性：不改变张量形状，与模型合并/微调兼容

#### 2.3 注意力机制配置

```python
'attention': {
    'global_defaults': {
        'enable_gqa': None,              # 是否启用 GQA
        'num_key_value_heads': None,     # K/V 头数
        'implementation': 'auto',        # 注意力实现方式
    },
}
```

**配置说明**：
- `enable_gqa`：`True` 启用 GQA，`False` 强制使用 MHA，`None` 使用模型默认值
- `num_key_value_heads`：指定 K/V 头数，必须整除 `num_attention_heads`
- `implementation`：`'auto'`、`'sdpa'`、`'default'` 选择注意力实现

#### 2.4 嵌入层配置

```python
'embedding': {
    'global_defaults': {
        'tie_embedding': False,          # 是否启用权重绑定
    },
}
```

**tie_embedding 说明**：
- `True`：输入嵌入和输出头共享权重，减少参数量
- `False`：独立权重（默认）
- **注意**：此配置应全局一致，避免跨阶段改变模型结构

### 3. 训练基础配置 (TRAINING_BASE_CONFIG)

```python
TRAINING_BASE_CONFIG = {
    'gradient_accumulation_steps': 3,     # 梯度累积步数
    'eval_batch_interval': {
        'rl_grpo': 10,                     # GRPO 阶段评估间隔
        'default': 100                     # 其他阶段默认评估间隔
    },
}
```

**配置项说明**：
- `gradient_accumulation_steps`：梯度累积步数，用于模拟更大的批次大小
- `eval_batch_interval`：评估间隔，不同阶段可以有不同的设置

### 4. 训练阶段配置 (TRAINING_STAGES_CONFIG)

每个训练阶段的配置包含以下字段：

```python
'stage_name': {
    'n_epochs': 1,                                    # 训练轮数
    'real_batch_size': 30,                            # 实际批次大小
    'file_dataset_class': 'PretrainStage0FileDataset', # 数据集类名
    'model_name': 'moe_250m_600m',                    # 模型名称
    'zero_stage': 3,                                  # DeepSpeed ZeRO 阶段
    'dataset_size': 14_000_000,                       # 数据集大小
    'learning_rate': {                                # 学习率配置
        'initial_lr': 1e-4,                          # 初始学习率
        'max_lr': 5e-4,                              # 最大学习率
        'min_lr': 1e-5,                              # 最小学习率
        'optim_type': 'lion',                         # 优化器类型
        'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'  # 调度器类型
    },
    'context_extension': { ... },                     # 上下文扩展配置（可选覆盖）
    'grpo_params': { ... },                           # GRPO 特定参数（可选）
    'dpo_loss': { ... },                              # DPO 特定参数（可选）
}
```

#### 4.1 学习率配置详解

```python
'learning_rate': {
    'initial_lr': 1e-4,      # 初始学习率
    'max_lr': 5e-4,          # 最大学习率
    'min_lr': 1e-5,          # 最小学习率
    'optim_type': 'lion',     # 优化器类型
    'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'  # 学习率调度器
}
```

**支持的优化器**：
- `'lion'`：现代优化器，内存效率高
- `'adam'`、`'adamw'`：经典优化器
- `'adafactor'`：内存友好优化器
- `'sophia'`、`'muon'`：实验性优化器

**支持的调度器**：
- `'linear_warmup_cosine_decay_sgdr'`：线性预热+余弦衰减+SGDR
- `'linear_warmup_linear_decay'`：线性预热+线性衰减
- `'inverse_square_root_decay'`：逆平方根衰减

#### 4.2 GRPO 特定配置

```python
'grpo_params': {
    'training': {
        'grpo_steps': 4,                    # GRPO 训练步数
        'group_size': 16,                   # 分组大小
        'mixup_alpha': 1.0,                 # Mixup 系数
    },
    'loss': {
        'loss_beta': 0.0,                   # PPO 系数
        'loss_clip_eps': 3e-4,              # 裁剪阈值
        'loss_clip_eps_high': 4e-4,         # 裁剪上限
        'loss_delta': None,                 # 损失增量
        'loss_importance_sampling_level': 'seq',  # 重要性采样级别
        'loss_type': 'grpo',                # 损失类型
        'target_kl': 0.015,                 # 目标 KL 散度
    },
    'decode': {
        'gen_max_new_tokens': 1024,         # 最大生成长度
        'gen_temperature': 1.0,             # 生成温度
        'gen_k': None,                      # Top-K 采样
        'gen_p': 0.85,                      # Top-P 采样
        'gen_suppress_tokens': None,        # 抑制词元
    }
}
```

#### 4.3 DPO 特定配置

```python
'dpo_loss': {
    'beta': 0.1,                           # DPO 温度系数
    'label_smoothing': 0.0,                 # 标签平滑
    'loss_mode': 'dpo',                    # 损失模式
    'nll_loss_coef': 0.2,                  # NLL 损失权重
    'cdpo_alpha': 0.0,                     # 保守 DPO 正则化强度
    'rdpo_delta': 0.0,                     # 鲁棒 DPO 阈值
}
```

**loss_mode 选项**：
- `'dpo'`：经典 DPO 损失
- `'ipo'`：平方损失，更稳定
- `'apo_zero'`：锚定式对齐（提升胜者）
- `'apo_down'`：锚定式对齐（降低胜/败者）

### 5. 模型合并配置 (MODEL_MERGE_CONFIG)

```python
MODEL_MERGE_CONFIG = {
    'driver': 'pytorch',                                   # 驱动类型
    'merge_method': 'linear',                              # 合并方法
    'dtype': 'float32',                                    # 数据类型
    'output_dir': '/path/to/merged_model',                 # 输出目录
    'sources': [                                           # 源模型列表
        {
            'name': 'pretrain_long_context',
            'type': 'ds',                                  # DeepSpeed 检查点
            'path': '/path/to/checkpoint/global_step5771',
            'weight': 0.7,                                 # 合并权重
            'convert_max_shard_size': None                 # 分片大小
        },
        # 更多源模型...
    ],
    'parameters': { 'normalize': True }                    # 合并参数
}
```

**driver 选项**：
- `'pytorch'`：使用 mergekit-pytorch，合并本地权重
- `'hf'`：使用 mergekit-yaml，从 HuggingFace 拉取模型

**merge_method 选项**：
- `'linear'`：线性加权合并
- `'ties'`：TIES 合并方法
- `'slerp'`：球面线性插值

### 6. 分词器配置 (TOKENIZER_CONFIG)

```python
TOKENIZER_CONFIG = {
    'parallelism': 'false',                 # 并行处理（暂未使用）
    'type': 'zh_llama',                     # 分词器类型
    'token_dir': './tokens/tokens_zh_llama/', # 分词器目录
}
```

**type 选项**：
- `'zh_llama'`：中文 LLaMA 分词器
- `'qwen'`：Qwen 分词器

### 7. 检查点配置 (CHECKPOINT_CONFIG)

```python
CHECKPOINT_CONFIG = {
    'name': 'ckpt.pth',             # 检查点文件名
    'max_to_keep': '10',            # 最多保留数量
    'save_best': '1',               # 是否保存最佳检查点
}
```

### 8. 运行时配置 (RUNTIME_CONFIG)

```python
RUNTIME_CONFIG = {
    'parallel_type': 'ds',                                 # 分布式类型
    'pytorch_cuda_alloc_conf': 'expandable_segments:True', # CUDA 内存配置
}
```

**parallel_type 选项**：
- `'ds'`：使用 DeepSpeed（推荐）
- `'dp'`：数据并行
- `'none'`：单机模式

## 配置修改指南

### 1. 基础路径修改

```python
# 修改为你的实际路径
DATA_CONFIG = {
    'data_root_dir': '/your/data/path/',
    'log_dir': './your_log_dir/',
    'dist_checkpoint_dir': '/your/checkpoint/path/',
}
```

### 2. 模型配置调整

```python
# 启用 GQA（减少内存使用）
MODEL_CONFIG['attention']['global_defaults'] = {
    'enable_gqa': True,
    'num_key_value_heads': 4,
    'implementation': 'auto',
}

# 启用权重绑定（减少参数量）
MODEL_CONFIG['embedding']['global_defaults'] = {
    'tie_embedding': True,
}
```

### 3. 训练参数调优

```python
# 调整预训练批次大小
TRAINING_STAGES_CONFIG['pretrain_base']['real_batch_size'] = 16

# 调整学习率
TRAINING_STAGES_CONFIG['pretrain_base']['learning_rate']['max_lr'] = 1e-4

# 修改优化器
TRAINING_STAGES_CONFIG['pretrain_base']['learning_rate']['optim_type'] = 'adamw'
```

### 4. 上下文长度配置

```python
# 更大的上下文长度
TRAINING_STAGES_CONFIG['pretrain_long_context']['context_extension'] = {
    'rope_type': 'yarn',
    'max_position_embeddings': 4096,
    'original_max_position_embeddings': 512,
}
```

## 配置验证

### 1. 静态验证

```bash
# 验证配置完整性
python scripts/verify_stage_configs.py
```

### 2. 运行时验证

```bash
# 冒烟测试，验证配置可用性
bash scripts/smoke.sh
```

### 3. 配置一致性检查

```bash
# 检查各阶段配置的一致性
python scripts/consistency_check.py
```
