# 快速开始指南

本指南介绍使用 StepOne 训练一个大模型的基本流程。

## 📥 训练数据准备

StepOne 复用了 [Cortex](https://github.com/qibin0506/Cortex) 项目的数据集，提供了已经预处理好的训练数据。

**开始训练前，请运行以下命令提前下载训练数据：**

```bash
# 下载预处理好的训练数据
bash data_pipeline/predownload_all_data.sh
```

这个脚本会从 ModelScope 下载 `cortex-train-data-v2` 数据集到 `./data` 目录，包含所有训练阶段所需的数据文件。

## 前置条件

确保你已经完成 [环境安装](installation.md)，包括：

- ✅ Python 3.9+ 环境
- ✅ PyTorch 和 CUDA 支持
- ✅ 项目依赖安装
- ✅ 训练数据下载完成（见上方）

## 快速开始

### 启动第一个训练任务

#### 分布式训练

```bash
# 分布式训练（默认）
# 会从根目录的 hostfile 文件读取机器列表
# 默认第一台机器作为主节点，其他机器作为从节点
bash train.sh pretrain_base

# 自定义主节点（覆盖 hostfile 配置）
bash train.sh pretrain_base --master_addr=192.168.1.100 --master_port=29501

# 自定义端口（默认端口为 29500）
bash train.sh pretrain_base --master_port=29501
```

**分布式训练说明**：
- `hostfile` 文件应放在项目根目录，格式为每行一个机器IP地址
- 如果未指定 `--master_addr`，则使用 hostfile 中的第一台机器
- 所有机器需要能够 SSH 免密登录到彼此
- 确保防火墙允许指定的端口通信

#### 单机训练

```bash
# 基础预训练阶段
bash train.sh pretrain_base --single-node
```

## 完整训练流程

StepOne 提供了完整的 LLM 训练流水线，按顺序执行以下 8 个阶段：

```bash
# 第1步：基础预训练（建立基础语言理解能力）
bash train.sh pretrain_base

# 第2步：长上下文预训练（扩展上下文长度处理能力，512 → 2048）
bash train.sh pretrain_long_context

# 第3步：思维链推理微调（增强逻辑推理和思维链能力）
bash train.sh sft_reasoning_cot

# 第4步：强化学习训练（通过奖励信号优化生成质量）
bash train.sh rl_grpo

# 第5步：指令混合微调（提升混合推理能力，可选择思考或不思考）
bash train.sh sft_instruction_mix

# 第6步：直接偏好优化（对齐模型到人类偏好）
bash train.sh dpo

# 第7步：模型权重合并（融合各阶段最佳权重）
python -m training.run_training --stage merge

# 第8步：启动 Web 推理服务器（提供推理服务）
python chat_server.py
```


## 训练脚本详解

### train.sh 使用方法

`train.sh` 是项目的核心训练启动脚本，提供了完整的训练流程管理。

#### 基本语法

```bash
bash train.sh [STAGE] [OPTIONS]
```

#### 支持的训练阶段

| 阶段名称 | 描述 | 用途 |
|----------|------|------|
| `pretrain_base` | 基础预训练 | 从零开始训练模型基础能力 |
| `pretrain_long_context` | 长上下文预训练 | 扩展模型上下文长度 |
| `sft_reasoning_cot` | 思维链推理微调 | 提升模型推理能力 |
| `rl_grpo` | 强化学习训练 | 通过奖励信号优化模型 |
| `sft_instruction_mix` | 指令混合微调 | 提升指令遵循能力 |
| `dpo` | 直接偏好优化 | 对齐模型到人类偏好 |

#### 常用选项

| 选项 | 说明 | 示例 |
|------|------|------|
| `--single-node` | 单机模式 | `--single-node` |
| `--master_addr=IP` | 主节点地址 | `--master_addr=192.168.1.100` |
| `--master_port=PORT` | 主节点端口 | `--master_port=29501` |
| `--help` | 显示帮助信息 | `--help` |

#### 实际使用示例

```bash
# 1. 单机基础预训练
bash train.sh pretrain_base --single-node

# 2. 分布式指令微调，自定义主节点
bash train.sh sft_instruction_mix --master_addr=192.168.1.100 --master_port=29501

# 3. 查看帮助信息
bash train.sh --help
```


## 训练过程监控

### 1. 实时日志查看

```bash
# 查看训练日志
tail -f ${LOG_DIR}/run.log

```

### 2. 训练进度检查

日志中会显示：
- 当前 epoch 和 batch
- 损失值变化
- 学习率调整
- 评估结果（如有）

```
[info] 训练脚本开始执行，时间: 2025-01-19T10:30:00+08:00
[info] 训练阶段: pretrain_base
[info] 日志目录: ./log_stage0_c2106b/
epoch:0, batch:100, loss:2.345, lr:0.0001
epoch:0, batch:200, loss:2.123, lr:0.0002
...
```

### 3. 检查点管理

训练过程中会自动保存检查点：
- **保存位置**：`DATA_CONFIG['dist_checkpoint_dir']`
- **保存频率**：根据 eval_batch_interval 配置
- **自动合并**：训练完成后自动合并为 FP32 权重

