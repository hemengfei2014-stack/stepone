# 核心模块 API 参考

本文档提供 StepOne 项目中核心模块的 API 参考和使用说明。

## 模块概览

StepOne 采用模块化架构，主要包含以下核心模块：

- **llm_model**：模型实现与配置
- **llm_trainer**：训练引擎与工具
- **data_pipeline**：数据处理管道
- **training**：训练入口与配置构建

## llm_model 模块

### 核心类

#### LlmModel

大语言模型的核心实现类。

```python
from llm_model import LlmModel, ModelConfig

# 创建模型
model = LlmModel(config)

# 前向传播
logits, past_key_values = model(
    input_ids,
    attention_mask=attention_mask,
    past_key_values=past_key_values,
    use_cache=True
)
```

**参数说明**：
- `config` (ModelConfig)：模型配置对象
- `input_ids` (torch.LongTensor)：输入 token IDs
- `attention_mask` (torch.BoolTensor)：注意力掩码
- `past_key_values` (Optional)：KV 缓存
- `use_cache` (bool)：是否使用 KV 缓存

**返回值**：
- `logits` (torch.FloatTensor)：输出 logits
- `past_key_values` (Optional)：更新后的 KV 缓存


### 配置类

#### ModelConfig

模型配置类，包含模型架构的所有参数。

```python
from llm_model import ModelConfig, RoPEConfig, MoEConfig

config = ModelConfig(
    vocab_size=32000,
    hidden_size=768,
    intermediate_size=2048,
    num_hidden_layers=12,
    num_attention_heads=12,
    num_key_value_heads=4,
    max_position_embeddings=2048,
    rope_config=RoPEConfig(
        rope_type='yarn',
        rope_theta=10000.0,
        factor=8.0
    ),
    moe_config=MoEConfig(
        num_experts_per_tok=2,
        n_routed_experts=8,
        n_shared_experts=1,
        aux_loss_alpha=0.1
    )
)
```

**主要参数**：
- `vocab_size` (int)：词表大小
- `hidden_size` (int)：隐藏层维度
- `intermediate_size` (int)：FFN 中间层维度
- `num_hidden_layers` (int)：隐藏层数量
- `num_attention_heads` (int)：注意力头数
- `num_key_value_heads` (int)：KV 头数（GQA）
- `max_position_embeddings` (int)：最大位置编码
- `rope_config` (RoPEConfig)：RoPE 配置
- `moe_config` (MoEConfig)：MoE 配置

#### RoPEConfig

旋转位置编码配置。

```python
from llm_model import RoPEConfig

rope_config = RoPEConfig(
    rope_type='yarn',                    # 'default' | 'dynamic' | 'yarn'
    rope_theta=10000.0,                  # RoPE 基频
    factor=8.0,                         # 缩放因子
    beta_fast=32,                       # YaRN 快速因子
    beta_slow=1,                        # YaRN 慢速因子
    mscale=1.0,                         # YaRN 缩放系数
    mscale_all_dim=0.5,                 # 全维度缩放
    attention_factor=1.0,               # 注意力因子
    pos_encoding_type='rope',            # 'rope' | 'nope' | 'hybrid'
    nope_stride=None,                   # Hybrid 模式跳过步长
    nope_start_layer=0,                 # Hybrid 模式起始层
    nope_layers=None                    # Hybrid 模式跳过层列表
)
```

#### MoEConfig

混合专家模型配置。

```python
from llm_model import MoEConfig

moe_config = MoEConfig(
    num_experts_per_tok=2,              # 每个token选择的专家数
    n_routed_experts=8,                 # 被路由的专家总数
    n_shared_experts=1,                 # 共享专家数
    scoring_func='softmax',             # 评分函数
    aux_loss_alpha=0.1,                 # 辅助损失系数
    seq_aux=True,                       # 序列级辅助损失
    norm_topk_prob=True                 # 标准化topk概率
)
```

### 工具函数

#### get_model_config_by_name

通过名称获取预定义模型配置。

```python
from llm_model.config import get_model_config_by_name

# 获取预定义配置
config = get_model_config_by_name('small_0.1b')

# 带位置编码配置
config = get_model_config_by_name(
    'small_0.1b',
    pos_encoding_type='hybrid',
    nope_stride=2,
    nope_start_layer=0
)
```

## llm_trainer 模块

### 核心训练器

#### Trainer

基础训练器，适用于预训练阶段。

```python
from llm_trainer import Trainer, TrainConfigBase

# 创建训练配置
config = TrainConfigBase(
    n_epochs=1,
    batch_size=32,
    model_config=model_config,
    file_dataset=file_dataset,
    gradient_accumulation_steps=4,
    eval_batch_interval=100
)

# 创建训练器
trainer = Trainer(config)

# 开始训练
trainer.train()
```

**主要方法**：
- `train()`：开始训练
- `evaluate()`：模型评估
- `save_checkpoint()`：保存检查点
- `load_checkpoint()`：加载检查点

#### SFTTrainer

监督微调训练器，适用于 SFT 阶段。

```python
from llm_trainer import SFTTrainer, SFTTrainConfig

# 创建 SFT 配置
config = SFTTrainConfig(
    n_epochs=3,
    batch_size=16,
    model_config=model_config,
    file_dataset=file_dataset,
    mask_prompt=True                      # 是否掩码提示部分
)

# 创建训练器
trainer = SFTTrainer(config)
trainer.train()
```

#### DPOTrainer

直接偏好优化训练器。

```python
from llm_trainer import DPOTrainer, DPOTrainConfig, DPOConfig

# DPO 配置
dpo_config = DPOConfig(
    loss_beta=0.1,
    loss_label_smoothing=0.0,
    nll_loss_coef=0.2,
    loss_mode='dpo'
)

# 训练配置
config = DPOTrainConfig(
    n_epochs=2,
    batch_size=4,
    model_config=model_config,
    file_dataset=dpo_dataset,
    dpo_config=dpo_config
)

# 创建训练器
trainer = DPOTrainer(config)
trainer.train()
```

#### GRPOTrainer

强化学习训练器。

```python
from llm_trainer import GRPOTrainer, GRPOTrainConfig, GRPOConfig

# GRPO 配置
grpo_config = GRPOConfig(
    grpo_steps=4,
    group_size=16,
    loss_beta=0.0,
    target_kl=0.015,
    gen_max_new_tokens=1024,
    gen_temperature=1.0,
    gen_p=0.85
)

# 训练配置
config = GRPOTrainConfig(
    n_epochs=1,
    batch_size=1,
    model_config=model_config,
    file_dataset=grpo_dataset,
    grpo_config=grpo_config
)

# 创建训练器
trainer = GRPOTrainer(config)
trainer.train()
```

### 配置类

#### TrainConfigBase

训练配置基类。

```python
from llm_trainer import TrainConfigBase

config = TrainConfigBase(
    n_epochs=1,                           # 训练轮数
    batch_size=32,                        # 批次大小
    model_config=model_config,            # 模型配置
    file_dataset=file_dataset,            # 数据集
    gradient_accumulation_steps=4,        # 梯度累积步数
    eval_batch_interval=100,              # 评估间隔
    optim_config=optim_config,            # 优化器配置
    ds_config=ds_config,                  # DeepSpeed 配置
    data_loader_config=data_loader_config, # 数据加载器配置
    eval_config=eval_config               # 评估配置
)
```

#### 配置类继承结构

StepOne 使用清晰的配置类继承结构来管理不同训练阶段的配置需求：

![训练配置类继承结构](../images/train_configs_structure.svg)

**主要配置类**：
- **TrainConfigBase**：所有训练配置的基类，包含通用参数
- **SFTTrainConfig**：监督微调配置，继承自 TrainConfigBase，添加 `mask_prompt` 参数
- **DPOTrainConfig**：DPO训练配置，继承自 TrainConfigBase，添加 `dpo_config` 参数
- **GRPOTrainConfig**：GRPO训练配置，继承自 TrainConfigBase，添加 `grpo_config` 参数
- **TrainConfig**：向后兼容配置，继承自 SFTTrainConfig，支持可选的 DPO 和 GRPO 配置

**子配置组件**：
- **DataLoaderConfig**：数据加载器配置（pin_memory、num_workers、shuffle、drop_last）
- **LossConfig**：损失函数配置（关键token、辅助损失等）
- **OptimConfig**：优化器配置（类型、学习率、调度器等）
- **DsConfig**：DeepSpeed配置（ZeRO、混合精度、梯度裁剪等）
- **DPOConfig**：DPO特定配置（损失参数、模式等）
- **GRPOConfig**：GRPO特定配置（训练步数、生成参数等）
- **KDConfig**：知识蒸馏配置（教师模型、蒸馏系数等）
- **EvalConfig**：评估配置（生成参数、采样策略等）

#### SFTTrainConfig / DPOTrainConfig / GRPOTrainConfig

特定训练阶段的配置类，继承自 TrainConfigBase 并添加特定参数。

### 优化器工厂

#### create_optimizer

创建优化器的工厂函数。

```python
from llm_trainer.optimization import create_optimizer

# 创建 Lion 优化器
optimizer = create_optimizer(
    model=model,
    optim_type='lion',
    initial_lr=1e-4,
    weight_decay=0.01
)

# 创建 AdamW 优化器
optimizer = create_optimizer(
    model=model,
    optim_type='adamw',
    initial_lr=2e-5,
    weight_decay=0.01,
    betas=(0.9, 0.999)
)
```

**支持的优化器**：
- `lion`：Lion 优化器
- `adam` / `adamw`：Adam 优化器
- `adafactor`：Adafactor 优化器
- `sophia`：SophiaG 优化器
- `muon`：Muon 优化器

### 学习率调度器工厂

#### create_scheduler

创建学习率调度器的工厂函数。

```python
from llm_trainer.optimization import create_scheduler

# 创建带预热的余弦衰减调度器
scheduler = create_scheduler(
    optimizer=optimizer,
    scheduler_type='linear_warmup_cosine_decay_sgdr',
    total_training_steps=10000,
    warmup_steps=1000,
    min_lr_ratio=0.1
)

# 创建逆平方根衰减调度器
scheduler = create_scheduler(
    optimizer=optimizer,
    scheduler_type='inverse_square_root_decay',
    total_training_steps=10000,
    warmup_steps=500
)
```

**支持的调度器**：
- `none`：无调度器
- `linear_warmup_cosine_decay_sgdr`：带预热的余弦衰减调度器
- `linear_warmup_linear_decay`：带预热的线性衰减调度器
- `inverse_square_root_decay`：逆平方根衰减调度器
- `warmup_stable_linear_decay`：稳定线性衰减调度器

**调度器特性**：
- **统一接口**：所有调度器都继承自 `LRScheduler` 抽象基类
- **状态管理**：支持检查点保存和恢复
- **梯度裁剪控制**：可配置是否在预热期间禁用梯度裁剪
- **实时监控**：提供当前步数和学习率属性

### 工具类

#### TrainerTools

训练工具的单例类。

```python
from llm_trainer import TrainerTools

# 获取工具实例
tools = TrainerTools()

# 分布式环境信息
print(f"Rank: {tools.rank}")
print(f"World size: {tools.world_size}")
print(f"Local rank: {tools.local_rank}")

# 模型和优化器访问
model = tools.get_model()
optimizer = tools.get_optimizer()

# 设备管理
device = tools.get_device()
```

## data_pipeline 模块

### 数据源类

#### FileDataset

文件数据集抽象基类。

```python
from data_pipeline.file_sources import FileDataset

# 使用预定义数据集
from data_pipeline.file_sources import PretrainStage0FileDataset

file_dataset = PretrainStage0FileDataset()
print(f"数据文件数量: {len(file_dataset)}")
print(f"第一个文件: {file_dataset[0]}")
```

#### 可用的数据集类

- `PretrainStage0FileDataset`：预训练阶段0数据
- `PretrainStage1FileDataset`：预训练阶段1数据
- `COTFileDataset`：思维链数据
- `GRPOFileDataset`：GRPO训练数据
- `MixFileDataset`：混合指令数据
- `DPOFileDataset`：DPO训练数据

### 样本数据集

#### TextDataset

文本数据集，用于预训练。

```python
from data_pipeline.sample_datasets import TextDataset

dataset = TextDataset(
    file_path=file_dataset[0],
    max_length=2048,
    stride=1024
)

print(f"样本数量: {len(dataset)}")
sample = dataset[0]
print(f"输入IDs形状: {sample['input_ids'].shape}")
```

#### LineByLineTextDataset

逐行文本数据集，用于 SFT。

```python
from data_pipeline.sample_datasets import LineByLineTextDataset

dataset = LineByLineTextDataset(
    file_path='sft_data.jsonl',
    tokenizer=tokenizer,
    max_length=2048
)
```

#### DPODataset

DPO训练数据集。

```python
from data_pipeline.sample_datasets import DPODataset

dataset = DPODataset(
    file_path='dpo_data.jsonl',
    tokenizer=tokenizer,
    max_length=2048
)
```

### 工具函数

#### estimate_data_size

估算数据集大小。

```python
from data_pipeline.data_utils import estimate_data_size

# 估算预训练数据规模
data_size = estimate_data_size(
    file_dataset=file_dataset,
    max_position_embeddings=2048,
    type='pretrain'
)

print(f"估算样本数: {data_size}")
```

## training 模块

### 统一训练入口

#### run_training.py

统一的训练入口脚本。

```python
# 命令行使用
python training/run_training.py --stage pretrain_base

# 带参数使用
python training/run_training.py \
  --stage sft_reasoning_cot \
  --eval_batch_interval 50 \
  --gradient_accumulation_steps 2
```

### 配置构建

#### _get_stage_config

获取训练阶段配置的函数。

```python
from training.config_builders import _get_stage_config

# 获取预训练配置
config = _get_stage_config('pretrain_base')

# 获取配置并覆盖参数
config = _get_stage_config(
    'sft_reasoning_cot',
    overrides={'batch_size': 8}
)
```

### 模型合并

#### run_model_merging.py

模型合并脚本。

```python
# 运行模型合并
python training/run_training.py --stage merge

# 或直接调用
from training.model_merging import merge_models

merge_models(
    config=MODEL_MERGE_CONFIG,
    output_dir='./merged_model'
)
```


## 使用示例

### 完整训练流程

```python
from training.config_builders import _get_stage_config
from llm_trainer import Trainer

# 获取训练配置
config = _get_stage_config('pretrain_base')

# 创建训练器
trainer = Trainer(config)

# 开始训练
trainer.train()
```

### 自定义模型训练

```python
from llm_model import LlmModel, ModelConfig
from llm_trainer import Trainer, TrainConfigBase
from llm_trainer.optimization import create_optimizer

# 创建模型配置
model_config = ModelConfig(
    vocab_size=32000,
    hidden_size=768,
    num_hidden_layers=12,
    num_attention_heads=12
)

# 创建模型
model = LlmModel(model_config)

# 创建优化器
optimizer = create_optimizer(
    model=model,
    optim_type='lion',
    initial_lr=1e-4
)

# 创建训练配置
train_config = TrainConfigBase(
    n_epochs=1,
    batch_size=32,
    model_config=model_config,
    file_dataset=file_dataset
)

# 创建训练器
trainer = Trainer(train_config, optimizer=optimizer)
trainer.train()
```
