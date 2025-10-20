# 训练阶段详解

StepOne 提供了一个完整的大模型训练流水线，包含 6 个核心训练阶段。每个阶段都有特定的目标和配置，可以根据需要选择执行部分或全部阶段。

## 训练流水线概览

```mermaid
graph LR
    A[pretrain_base<br/>基础预训练] --> B[pretrain_long_context<br/>长上下文预训练]
    B --> C[sft_reasoning_cot<br/>思维链推理微调]
    C --> D[rl_grpo<br/>强化学习训练]
    D --> E[sft_instruction_mix<br/>指令混合微调]
    E --> F[dpo<br/>直接偏好优化]
    F --> G[merge<br/>模型合并]
```

## 1. pretrain_base - 基础预训练

### 目标与用途

从零开始训练模型的基础语言理解能力，建立基本的词汇、语法和世界知识。

### 配置特点

```python
'pretrain_base': {
    'n_epochs': 1,
    'real_batch_size': 30,
    'file_dataset_class': 'PretrainStage0FileDataset',
    'model_name': 'moe_250m_600m',
    'zero_stage': 3,
    'dataset_size': 14_000_000,
    'learning_rate': {
        'initial_lr': 1e-4,
        'max_lr': 5e-4,
        'min_lr': 1e-5,
        'optim_type': 'lion',
        'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'
    },
    'context_extension': {
        'rope_type': 'default',
        'max_position_embeddings': 512,
        'original_max_position_embeddings': None,
    },
}
```

### 核心特征

- **上下文长度**：512 tokens（较短，适合基础训练）
- **数据规模**：14M 样本，大规模文本数据
- **模型架构**：MoE 250M+600M（激活参数 250M，总参数 600M）
- **位置编码**：标准 RoPE，不进行上下文扩展
- **优化策略**：Lion 优化器 + 线性预热余弦衰减调度

### 数据要求

训练数据应该是：
- 高质量的大规模文本语料
- 涵盖多种领域和主题
- 经过清洗和预处理
- 格式：纯文本或结构化文档


### 启动命令

```bash

# 分布式训练
bash train.sh pretrain_base


```

### 预期结果

- 模型具备基础的语言理解能力
- 可以进行基本的文本生成
- 为后续微调阶段提供良好的初始化

## 2. pretrain_long_context - 长上下文预训练

### 目标与用途

在基础预训练的基础上，扩展模型的上下文理解能力，使其能够处理更长的文本序列。

### 配置特点

```python
'pretrain_long_context': {
    'n_epochs': 1,
    'real_batch_size': 10,                    # 更小的批次大小
    'file_dataset_class': 'PretrainStage1FileDataset',
    'model_name': 'moe_250m_600m',
    'dataset_size': 700_000,                  # 较少但更长的数据
    'learning_rate': {
        'initial_lr': 1e-4,
        'max_lr': 5e-4,
        'min_lr': 1e-5,
        'optim_type': 'lion',
        'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'
    },
    'context_extension': {
        'rope_type': 'yarn',                  # 使用 YaRN 扩展
        'max_position_embeddings': 2048,      # 4倍上下文扩展
        'original_max_position_embeddings': 512,
    },
}
```

### 核心特征

- **上下文扩展**：512 → 2048 tokens（4倍扩展）
- **位置编码**：YaRN 静态缩放技术
- **批次大小**：10（更小，适应更长序列）
- **数据规模**：700K 样本（较少但每样本更长）
- **训练策略**：基于 pretrain_base 权重继续训练

### YaRN 上下文扩展技术

YaRN (Yet another RoPE extensioN) 是一种先进的位置编码扩展技术：

- **静态扩展**：无需新增参数，通过数学缩放实现
- **插值方法**：保持位置编码的连续性
- **数值稳定**：避免了传统方法的数值不稳定问题
- **兼容性好**：与后续微调和合并兼容

### 数据要求

- 长文本文档（书籍、论文、长文章等）
- 文档长度应在 1024-2048 tokens 范围内
- 保持内容的完整性和连贯性
- 多样化的长文本领域


### 启动命令

```bash
# 确保 pretrain_base 已完成
bash train.sh pretrain_long_context
```

### 预期结果

- 模型可以处理 2048 tokens 的长文本
- 在长文本任务上表现显著提升
- 保持短文本性能的同时扩展长文本能力

## 3. sft_reasoning_cot - 思维链推理微调

### 目标与用途

通过思维链（Chain-of-Thought）数据训练，提升模型的逻辑推理和逐步思考能力。

### 配置特点

```python
'sft_reasoning_cot': {
    'n_epochs': 2,                           # 更多轮数
    'real_batch_size': 6,                    # 较小批次
    'file_dataset_class': 'COTFileDataset',
    'model_name': 'moe_250m_600m',
    'dataset_size': 107041,                  # 高质量推理数据
    'learning_rate': {
        'initial_lr': 1e-5,                  # 更低学习率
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
}
```

### 核心特征

- **数据特点**：思维链格式的问答对
- **训练轮数**：2 轮（更充分的微调）
- **学习率**：较低（1e-5），避免灾难性遗忘
- **批次大小**：6（小批次，精细调整）
- **上下文长度**：保持 2048

### 思维链数据格式

思维链数据通常包含：
- **问题**：需要推理的复杂问题
- **思考过程**：逐步的推理步骤
- **最终答案**：基于推理的答案

示例格式：
```
问题：一个农夫有17只羊，除了9只以外都病死了。他还剩下几只羊？

思考过程：
1. 农夫总共有17只羊
2. 除了9只以外都病死了，意味着这9只是活着的
3. 所以农夫还剩下9只活羊

答案：9只
```

### 数据要求

- 高质量的推理数据集
- 包含逐步思考过程
- 覆盖多种推理类型（数学、逻辑、常识等）
- 问题和答案的准确性


### 启动命令

```bash
# 基于长上下文预训练结果
bash train.sh sft_reasoning_cot
```

### 预期结果

- 模型具备逐步推理能力
- 在复杂问题上表现更好
- 可以解释思考过程
- 提升答案的准确性

## 4. rl_grpo - 强化学习训练

### 目标与用途

通过强化学习（GRPO 算法）进一步优化模型，基于奖励信号提升生成质量。

### 配置特点

```python
'rl_grpo': {
    'n_epochs': 1,
    'real_batch_size': 1,                    # 极小批次
    'file_dataset_class': 'GRPOFileDataset',
    'model_name': 'moe_250m_600m',
    'dataset_size': 8792,                    # 高质量奖励数据
    'learning_rate': {
        'initial_lr': 1e-6,                  # 很低的学习率
        'max_lr': 5e-6,
        'min_lr': 1e-7,
        'optim_type': 'lion',
        'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'
    },
    'grpo_params': {
        'training': {
            'grpo_steps': 4,                 # GRPO 训练步数
            'group_size': 16,                # 分组大小
            'mixup_alpha': 1.0,              # Mixup 系数
        },
        'loss': {
            'loss_beta': 0.0,                # PPO 系数
            'loss_clip_eps': 3e-4,           # 裁剪阈值
            'target_kl': 0.015,              # 目标 KL 散度
            'loss_type': 'grpo',             # GRPO 损失类型
        },
        'decode': {
            'gen_max_new_tokens': 1024,      # 最大生成长度
            'gen_temperature': 1.0,          # 生成温度
            'gen_p': 0.85,                   # Top-P 采样
        }
    },
}
```

### GRPO 算法说明

GRPO (Group Relative Policy Optimization) 算法特性：

- **分组优化**：将样本分组进行策略优化
- **相对策略**：基于相对性能进行更新
- **稳定性**：相比传统 PPO 更加稳定
- **效率**：样本利用率更高

### 核心特征

- **批次大小**：1（极小批次，精细控制）
- **学习率**：极低（1e-6），避免策略突变
- **训练步数**：4 步 GRPO 优化
- **生成参数**：可配置的生成策略
- **奖励机制**：基于多种奖励函数

### 训练流程

1. **生成阶段**：模型生成多个候选响应
2. **评估阶段**：使用奖励函数评估生成质量
3. **分组阶段**：将样本按性能分组
4. **优化阶段**：基于分组信息优化策略
5. **迭代更新**：重复上述过程

### 数据要求

- 高质量的提示-响应对
- 可量化的奖励信号
- 多样化的评估维度
- 人类偏好数据


### 启动命令

```bash
# 基于微调后的模型
bash train.sh rl_grpo
```

### 预期结果

- 生成质量显著提升
- 更符合人类偏好
- 在特定任务上表现更好
- 减少有害或不恰当的输出

## 5. sft_instruction_mix - 指令混合微调

### 目标与用途

通过混合推理训练，提升模型在不同场景下控制思考过程的能力，让模型能够根据需要选择是否进行逐步思考。

### 配置特点

```python
'sft_instruction_mix': {
    'n_epochs': 2,
    'real_batch_size': 12,                   # 中等批次大小
    'file_dataset_class': 'MixFileDataset',
    'model_name': 'moe_250m_600m',
    'dataset_size': 190247,                  # 大规模指令数据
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
}
```

### 核心特征

- **混合推理能力**：让模型学会控制思考过程
- **选择性思考**：可以根据任务复杂度选择是否进行思维链推理
- **数据多样性**：混合多种类型的指令数据
- **任务覆盖**：对话、写作、分析、创作等
- **批次大小**：12（平衡训练效率和稳定性）
- **数据规模**：190K 样本（相对较大）

### 混合推理训练

混合推理数据包含两种模式：
- **思考模式**：需要逐步推理的复杂问题，展示完整的思考过程
- **直接模式**：简单或熟练的问题，直接给出答案

通过这种对比训练，模型学会：
- 识别问题复杂度
- 决定是否需要思考过程
- 在合适的时候使用思维链
- 在简单问题上直接回答

### 指令数据类型

混合数据通常包含：
- **对话数据**：多轮对话，问答交互
- **写作任务**：文章、邮件、报告写作
- **分析任务**：文本分析、数据处理
- **创作任务**：故事、诗歌、创意写作
- **工具使用**：API 调用、代码执行
- **翻译任务**：多语言翻译
- **推理对比**：同一问题的不同回答方式

### 数据要求

- 高质量的指令-响应对
- 包含思考与直接回答的对比数据
- 覆盖多样化的任务类型
- 指令的清晰性和可执行性
- 响应的准确性和有用性


### 启动命令

```bash
# 可以基于 pretrain_long_context 或 sft_reasoning_cot
bash train.sh sft_instruction_mix
```

### 预期结果

- 模型具备混合推理能力
- 能根据任务需要选择思考或直接回答
- 在复杂问题上进行逐步推理
- 在简单问题上快速响应
- 提升用户交互体验和效率

## 6. dpo - 直接偏好优化

### 目标与用途

通过直接偏好优化（DPO）进一步对齐模型到人类偏好，提升回答质量和安全性。

### 配置特点

```python
'dpo': {
    'n_epochs': 2,
    'real_batch_size': 4,                    # 小批次
    'file_dataset_class': 'DPOFileDataset',
    'model_name': 'moe_250m_600m',
    'dataset_size': 19942,                   # 偏好对比数据
    'learning_rate': {
        'initial_lr': 1e-6,                  # 极低学习率
        'max_lr': 5e-6,
        'min_lr': 1e-7,
        'optim_type': 'lion',
        'lr_scheduler_type': 'linear_warmup_cosine_decay_sgdr'
    },
    'dpo_loss': {
        'beta': 0.1,                         # DPO 温度系数
        'label_smoothing': 0.0,              # 标签平滑
        'loss_mode': 'dpo',                  # 损失模式
        'nll_loss_coef': 0.2,                # NLL 损失权重
        'cdpo_alpha': 0.0,                   # 保守 DPO 正则化
        'rdpo_delta': 0.0,                   # 鲁棒 DPO 阈值
    },
}
```

### DPO 算法说明

DPO (Direct Preference Optimization) 是一种直接从偏好数据学习的算法：

- **直接优化**：直接从偏好数据学习，无需奖励模型
- **稳定性**：相比 RLHF 更加稳定
- **效率**：训练过程更简单高效
- **效果**：在人类对齐任务上表现优异

### 损失模式选择

| 模式 | 特点 | 适用场景 |
|------|------|----------|
| `dpo` | 经典 DPO 损失 | 通用场景 |
| `ipo` | 平方损失，更稳定 | 高稳定性要求 |
| `apo_zero` | 锚定式，提升胜者 | 提升优质回答 |
| `apo_down` | 锚定式，降低胜败者 | 避免过度自信 |

### 数据要求

- 偏好对比数据（chosen vs rejected）
- 高质量的人类标注
- 多样化的偏好场景
- 平衡的数据分布


### 启动命令

```bash
# 基于强化学习训练后的模型
bash train.sh dpo
```

### 预期结果

- 更符合人类偏好
- 回答质量提升
- 安全性增强
- 用户体验改善

## 7. merge - 模型合并

### 目标与用途

将多个训练阶段的模型权重合并，融合不同阶段的专长，得到最终的综合模型。

### 配置特点

```python
MODEL_MERGE_CONFIG = {
    'driver': 'pytorch',
    'merge_method': 'linear',
    'dtype': 'float32',
    'output_dir': '/path/to/merged_model',
    'sources': [
        {
            'name': 'pretrain_long_context',
            'type': 'ds',
            'path': '/path/to/checkpoint/global_step5771',
            'weight': 0.7,                         # 合并权重
            'convert_max_shard_size': None
        },
        {
            'name': 'sft_reasoning_cot',
            'type': 'ds',
            'path': '/path/to/checkpoint/global_step1766',
            'weight': 0.3,
            'convert_max_shard_size': None
        }
    ],
    'parameters': { 'normalize': True }
}
```

### 合并策略

- **线性合并**：加权平均多个模型的权重
- **权重分配**：根据任务重要性分配权重
- **归一化**：确保合并后的权重合理
- **验证**：验证合并后模型的可用性


### 启动命令

```bash
# 运行模型合并
python -m training.run_training --stage merge

# 验证合并结果
python scripts/verify_merged_weights.py --weights ./merged_model --model-name moe_250m_600m
```

## 训练策略建议

### 完整训练流程

对于最佳效果，建议按以下顺序执行：

1. **pretrain_base** → 建立基础能力
2. **pretrain_long_context** → 扩展上下文长度
3. **sft_reasoning_cot** → 思维链推理能力
4. **rl_grpo** → 强化学习优化
5. **sft_instruction_mix** → 混合推理能力
6. **dpo** → 偏好对齐
7. **merge** → 最终融合

### 部分训练流程

根据具体需求选择：

- **基础模型**：pretrain_base + pretrain_long_context
- **推理模型**：添加 sft_reasoning_cot
- **优化模型**：添加 rl_grpo
- **智能模型**：添加 sft_instruction_mix
- **对齐模型**：添加 dpo
- **完整模型**：执行完整流程

### 资源需求

| 阶段 | GPU 显存 | 训练时间 | 数据需求 |
|------|----------|----------|----------|
| pretrain_base | 16GB+ | 数天 | 大规模文本 |
| pretrain_long_context | 16GB+ | 数天 | 长文本数据 |
| sft_reasoning_cot | 12GB+ | 1-2天 | 推理数据 |
| rl_grpo | 16GB+ | 2-3天 | 奖励数据 |
| sft_instruction_mix | 12GB+ | 1-2天 | 混合推理数据 |
| dpo | 12GB+ | 1天 | 偏好数据 |

## 监控与评估

### 训练监控

```bash
# 实时查看训练日志
tail -f ${LOG_DIR}/run.log

# 绘制损失曲线
python scripts/plot_loss.py --log ${LOG_DIR}/run.log --outdir ./logs/

# 绘制学习率曲线
python scripts/plot_lr.py --log ${LOG_DIR}/lr.txt --out ./lr_curve.png
```

### 模型评估

- **困惑度评估**：衡量语言建模能力
- **下游任务评估**：在具体任务上测试性能
- **人工评估**：人工判断生成质量
- **安全评估**：检查有害内容生成

