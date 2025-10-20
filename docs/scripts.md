# 工具脚本使用说明

StepOne 项目提供了丰富的工具脚本，用于数据处理、模型训练、可视化、验证等任务。本文档详细介绍这些脚本的使用方法。

## 脚本分类

### 1. 训练相关脚本
- `train.sh` - 主训练启动脚本
- `training/run_training.py` - 统一训练入口
- `training/model_merging.py` - 模型合并脚本

### 2. 测试和实验脚本
- `scripts/test_optimizers/` - 优化器测试
- `scripts/test_schedulers/` - 调度器测试
- `scripts/model_params_tool/` - 模型参数计算工具

### 3. 数据处理脚本
- `scripts/predownload_all_data.py` - 数据预下载
- `scripts/build_qwen_tokenizer_dir.py` - 分词器构建
- `scripts/process_data.py` - 数据预处理

### 4. 权重处理脚本
- `scripts/zero_to_fp32.py` - ZeRO权重合并
- `scripts/verify_merged_weights.py` - 合并权重验证
- `scripts/cpu_merge_demo.py` - CPU合并演示

### 5. 可视化脚本
- `scripts/plot_loss.py` - 损失曲线绘制
- `scripts/plot_lr.py` - 学习率曲线绘制

### 6. 验证和测试脚本
- `scripts/smoke.sh` - 冒烟测试
- `scripts/verify_stage_configs.py` - 配置验证
- `scripts/verify_pos_encoding.py` - 位置编码验证
- `scripts/verify_gqa.py` - GQA验证
- `scripts/verify_zero_allow_untested_optimizer.py` - 优化器验证

### 7. 工具和实用脚本
- `scripts/check_token_ids.py` - Token ID检查
- `scripts/test_qwen_tokenizer.py` - 分词器测试
- `scripts/count_tokens.sh` - 词表大小统计
- `scripts/check_disk_type.sh` - 磁盘类型检查

## 详细使用说明

### 训练相关脚本

#### train.sh - 主训练启动脚本

这是最重要的训练脚本，提供完整的训练流程管理。

**基本用法**：
```bash
# 基础训练
bash train.sh <stage_name>

# 单机训练
bash train.sh <stage_name> --single-node

# 分布式训练（默认）
bash train.sh <stage_name>

# 自定义主节点
bash train.sh <stage_name> --master_addr=192.168.1.100 --master_port=29501
```

**支持的训练阶段**：
- `pretrain_base` - 基础预训练
- `pretrain_long_context` - 长上下文预训练
- `sft_reasoning_cot` - 思维链推理微调
- `rl_grpo` - 强化学习训练
- `sft_instruction_mix` - 指令混合微调
- `dpo` - 直接偏好优化

**主要功能**：
- 自动环境变量设置
- DeepSpeed版本检查
- GPU可用性检测
- 训练日志统一管理
- 自动权重合并
- Git环境快照

**示例**：
```bash
# 单机预训练
bash train.sh pretrain_base --single-node

# 分布式SFT训练
bash train.sh sft_reasoning_cot --master_addr=192.168.1.100
```

#### training/run_training.py - 统一训练入口

提供程序化的训练入口，支持各种参数配置。

**直接调用**：
```bash
# 单机调试
python training/run_training.py --stage pretrain_base
```

**程序化调用**：
```python
from training.run_training import main

# 在代码中调用
main(['--stage', 'pretrain_base', '--single-node'])
```

#### training/model_merging.py - 模型合并

使用MergeKit合并多个模型的权重。

**命令行调用**：
```bash
# 运行合并阶段
python -m training.run_training --stage merge

# 直接调用合并脚本
python training/model_merging.py
```

**配置要求**：
需要在 `config.py` 中配置 `MODEL_MERGE_CONFIG`。

### 测试和实验脚本

#### scripts/test_optimizers/ - 优化器测试

测试多种优化器在不同配置下的性能。

**批量测试**：
```bash
# PyTorch优化器测试
bash scripts/test_optimizers/test_pytorch_optimizers.sh

# DeepSpeed优化器测试
bash scripts/test_optimizers/test_deepspeed_optimizers.sh

# 指定日志目录
bash scripts/test_optimizers/test_deepspeed_optimizers.sh --log-dir log/v4
```

**测试覆盖**：
- 优化器：Lion, SophiaG, Muon, Adafactor, Adam, AdamW
- 配置：ZeRO-0/1/2/3, FP16/BF16, CPU Offload
- 日志：每个组合独立日志文件

#### scripts/test_schedulers/ - 调度器测试

测试多种学习率调度器的性能。

**批量测试**：
```bash
# 测试所有调度器
bash scripts/test_schedulers/test_deepspeed_schedulers.sh

# 测试特定类型
bash scripts/test_schedulers/test_deepspeed_schedulers.sh --scheduler-type pytorch

# 指定DeepSpeed配置
bash scripts/test_schedulers/test_deepspeed_schedulers.sh --ds-config stage2
```

**支持调度器**：
- DeepSpeed原生：warmup, warmup_decay, warmup_cosine, onecycle
- PyTorch：step, multistep, exponential, cosine, linear等

#### scripts/model_params_tool/ - 模型参数计算

计算模型参数量和内存占用。

**使用Python配置**：
```bash
PYTHONPATH=. TOKEN_DIR=./tokens/tokens_zh_llama/ \
TOKENIZERS_TYPE=zh_llama \
python scripts/model_params_tool/calc_model_params.py \
  --config_py scripts/model_params_tool/stage0_model_config.py \
  --config_symbol get_config \
  --dtype bf16
```

**使用JSON配置**：
```bash
PYTHONPATH=. TOKEN_DIR=./tokens TOKENIZERS_TYPE=zh_llama \
bash scripts/model_params_tool/run.sh json
```

**输出信息**：
- 总参数量
- 各组件参数分布
- 内存占用估算
- 每层平均参数量

### 数据处理脚本

#### scripts/predownload_all_data.py - 数据预下载

从ModelScope数据集下载训练所需的全部数据文件。

**用法**：
```bash
# 下载所有训练数据
python scripts/predownload_all_data.py

# 指定输出目录
python scripts/predownload_all_data.py --output_dir ./my_data
```

**功能**：
- 自动跳过已存在的文件
- 显示下载进度
- 支持断点续传

**输出**：
- 数据文件保存到 `config.DATA_CONFIG['data_root_dir']`
- 支持多个训练阶段的数据集

#### scripts/build_qwen_tokenizer_dir.py - 分词器构建

从HuggingFace仓库或本地模型目录收集分词器资产。

**基本用法**：
```bash
# 使用Qwen2-7B作为基础
python scripts/build_qwen_tokenizer_dir.py \
  --base Qwen/Qwen2-7B \
  --out ./tokens/tokens_qwen

# 使用本地模型
python scripts/build_qwen_tokenizer_dir.py \
  --base /path/to/local/model \
  --out ./tokens/tokens_local
```

**参数说明**：
- `--base`：基础模型路径或HuggingFace模型ID
- `--out`：输出目录
- `--project-tokens`：项目特殊token列表
- `--pad-token`：指定pad token
- `--unk-token`：指定unknown token
- `--eos-token`：指定end-of-sequence token

**示例**：
```bash
# 添加自定义token
python scripts/build_qwen_tokenizer_dir.py \
  --base Qwen/Qwen2-7B \
  --out ./tokens/tokens_custom \
  --project-tokens "<pad>" "<unk>" "<user>" "<assistant>" \
  --pad-token "<pad>"
```

#### scripts/process_data.py - 数据预处理

提供数据清洗、格式转换等预处理功能。

**使用方法**：
```python
# 作为模块导入
from scripts.process_data import DataProcessor

processor = DataProcessor()
cleaned_data = processor.clean_text(raw_text)
formatted_data = processor.format_for_training(cleaned_data)

# 命令行使用
python scripts/process_data.py --input raw_data.txt --output processed_data.jsonl
```

### 权重处理脚本

#### scripts/zero_to_fp32.py - ZeRO权重合并

将DeepSpeed ZeRO检查点合并为FP32权重。

**基本用法**：
```bash
# 合并最新检查点
python scripts/zero_to_fp32.py /path/to/checkpoints /path/to/output

# 指定特定检查点
python scripts/zero_to_fp32.py /path/to/checkpoints /path/to/output --tag global_step1000

# 安全序列化格式
python scripts/zero_to_fp32.py /path/to/checkpoints /path/to/output --safe_serialization

# 指定分片大小
python scripts/zero_to_fp32.py /path/to/checkpoints /path/to/output --max_shard_size 5GB
```

**参数说明**：
- `checkpoint_dir`：检查点目录路径
- `output_dir`：输出目录路径
- `--tag`：指定检查点标签（如global_step1000）
- `--safe_serialization`：使用safetensors格式
- `--max_shard_size`：分片大小限制

**示例**：
```bash
# 合并分布式训练的检查点
python scripts/zero_to_fp32.py \
  /nas/ckpts/pretrain_base \
  ./merged_weights \
  --tag global_step5000 \
  --safe_serialization \
  --max_shard_size 2GB
```

#### scripts/verify_merged_weights.py - 合并权重验证

验证合并后的模型权重是否可以正常加载。

**用法**：
```bash
# 验证合并权重
python scripts/verify_merged_weights.py \
  --weights ./merged_model \
  --model-name moe_250m_600m

# 指定检查点目录
python scripts/verify_merged_weights.py \
  --weights /path/to/checkpoint \
  --model-name small_0.1b \
  --checkpoint-type hf
```

**参数说明**：
- `--weights`：权重文件路径或目录
- `--model-name`：模型配置名称
- `--checkpoint-type`：检查点类型（ds/hf）
- `--verbose`：详细输出

#### scripts/cpu_merge_demo.py - CPU合并演示

在CPU上演示模型权重合并流程。

**用法**：
```bash
# 运行CPU合并演示
python scripts/cpu_merge_demo.py

# 指定输出目录
python scripts/cpu_merge_demo.py --output_dir ./demo_output
```

**功能**：
- 演示Dense和MoE模型的线性合并
- 提供合并流程的参考实现
- 无需GPU即可运行

### 可视化脚本

#### scripts/plot_loss.py - 损失曲线绘制

从训练日志中解析并绘制损失曲线。

**基本用法**：
```bash
# 绘制损失曲线
python scripts/plot_loss.py --log ./log/run.log --outdir ./plots

# 设置平滑参数
python scripts/plot_loss.py \
  --log ./log/run.log \
  --outdir ./plots \
  --ema 0.1 \
  --title "Training Loss Curve"
```

**参数说明**：
- `--log`：日志文件路径
- `--outdir`：输出目录
- `--ema`：指数移动平均平滑系数
- `--title`：图表标题
- `--dpi`：图像分辨率

**输出**：
- `loss_curve.png`：损失曲线图
- `loss_series.csv`：损失数据CSV文件

#### scripts/plot_lr.py - 学习率曲线绘制

绘制学习率调度曲线。

**用法**：
```bash
# 绘制学习率曲线
python scripts/plot_lr.py --log ./log/lr.txt --out ./lr_curve.png

# 设置平滑参数
python scripts/plot_lr.py \
  --log ./log/lr.txt \
  --out ./lr_curve.png \
  --smooth 51 \
  --dpi 150
```

**参数说明**：
- `--log`：学习率日志文件
- `--out`：输出图片路径
- `--smooth`：平滑窗口大小
- `--dpi`：图像分辨率

### 验证和测试脚本

#### scripts/smoke.sh - 冒烟测试

执行完整的环境和配置检查。

**用法**：
```bash
# 运行冒烟测试
bash scripts/smoke.sh

# 查看详细输出
bash scripts/smoke.sh 2>&1 | tee smoke_test.log
```

**检查内容**：
- Python环境验证
- 依赖包安装检查
- 配置文件语法验证
- 模块导入测试
- 基础功能测试

#### scripts/verify_stage_configs.py - 配置验证

静态验证训练阶段配置的完整性。

**用法**：
```bash
# 验证所有配置
python scripts/verify_stage_configs.py

# 验证特定阶段
python scripts/verify_stage_configs.py --stage pretrain_base

# 详细输出
python scripts/verify_stage_configs.py --verbose
```

**验证内容**：
- 配置参数完整性
- 参数类型和范围检查
- 阶段间一致性检查
- 模型和数据集配置验证

#### scripts/verify_pos_encoding.py - 位置编码验证

验证位置编码配置的一致性。

**用法**：
```bash
# 验证位置编码配置
python scripts/verify_pos_encoding.py --stage pretrain_long_context

# 验证所有阶段
python scripts/verify_pos_encoding.py --all-stages

# 输出详细信息
python scripts/verify_pos_encoding.py --stage pretrain_long_context --verbose
```

#### scripts/verify_gqa.py - GQA验证

验证分组查询注意力配置。

**用法**：
```bash
# 验证GQA配置
python scripts/verify_gqa.py --stage pretrain_base --model-name moe_250m_600m

# 检查KV缓存节省
python scripts/verify_gqa.py --stage pretrain_base --model-name moe_250m_600m --verbose
```

#### scripts/verify_zero_allow_untested_optimizer.py - 优化器验证

验证DeepSpeed未信任优化器配置。

**用法**：
```bash
# 验证优化器配置
python scripts/verify_zero_allow_untested_optimizer.py

# 检查特定配置
python scripts/verify_zero_allow_untested_optimizer.py --config-file ./ds_config.json
```

### 工具和实用脚本

#### scripts/check_token_ids.py - Token ID检查

检查分词器中特定token的ID和编码信息。

**用法**：
```bash
# 检查特定token
python scripts/check_token_ids.py \
  --tokenizer_dir ./tokens/tokens_qwen \
  --tokens "</s>" "<pad>" "<user>"

# 输出详细信息
python scripts/check_token_ids.py \
  --tokenizer_dir ./tokens/tokens_qwen \
  --tokens "<user>" "<assistant>" \
  --verbose
```

**输出信息**：
- Token ID
- 编码长度（不含特殊token）
- Token文本
- 解码结果

#### scripts/test_qwen_tokenizer.py - 分词器测试

对Qwen分词器进行全面的编码/解码测试。

**用法**：
```bash
# 运行分词器测试
python scripts/test_qwen_tokenizer.py

# 指定分词器目录
python scripts/test_qwen_tokenizer.py --tokenizer_dir ./tokens/tokens_custom

# 详细测试
python scripts/test_qwen_tokenizer.py --verbose
```

**测试内容**：
- 基础编码/解码
- 特殊符号处理
- 中英文混合文本
- 批量处理
- 截断测试

#### scripts/count_tokens.sh - 词表大小统计

统计分词器的词表大小。

**用法**：
```bash
# 使用默认分词器
TOKEN_DIR=./tokens/tokens_zh_llama bash scripts/count_tokens.sh

# 指定分词器目录
TOKEN_DIR=./tokens/tokens_qwen bash scripts/count_tokens.sh

# 设置分词器类型
TOKENIZER_TYPE=qwen TOKEN_DIR=./tokens/tokens_qwen bash scripts/count_tokens.sh
```

#### scripts/check_disk_type.sh - 磁盘类型检查

检测指定目录所在磁盘的类型和性能。

**基本用法**：
```bash
# 检查磁盘类型
bash scripts/check_disk_type.sh /path/to/directory

# 运行性能测试
RUN_BENCH=1 bash scripts/check_disk_type.sh /path/to/directory

# 指定测试大小
RUN_BENCH=1 BENCH_SIZE_GB=2 bash scripts/check_disk_type.sh /path/to/directory
```

**环境变量**：
- `RUN_BENCH=1`：启用性能测试
- `BENCH_SIZE_GB=1`：测试数据大小（GB）

**输出信息**：
- 磁盘类型（NVMe SSD/SATA SSD/HDD）
- 文件系统信息
- 读写性能（如果启用测试）

## 脚本使用最佳实践

### 1. 环境检查流程

```bash
# 1. 基础环境检查
bash scripts/smoke.sh

# 2. 配置验证
python scripts/verify_stage_configs.py

# 3. 分词器检查
python scripts/check_token_ids.py --tokenizer_dir ./tokens/tokens_zh_llama

# 4. 磁盘性能检查
bash scripts/check_disk_type.sh ./data
```

### 2. 训练前准备

```bash
# 1. 下载数据
python scripts/predownload_all_data.py

# 2. 准备分词器
python scripts/build_qwen_tokenizer_dir.py --base Qwen/Qwen2-7B --out ./tokens/tokens_qwen

# 3. 验证配置
python scripts/verify_stage_configs.py --verbose
```

### 3. 训练过程监控

```bash
# 1. 启动训练
bash train.sh pretrain_base --single-node

# 2. 监控日志（另一个终端）
tail -f ${LOG_DIR}/run.log

# 3. 绘制损失曲线
python scripts/plot_loss.py --log ${LOG_DIR}/run.log --outdir ./plots
```

### 4. 训练后处理

```bash
# 1. 验证检查点
python scripts/verify_merged_weights.py --weights ./last_checkpoint.bin --model-name moe_250m_600m

# 2. 生成可视化报告
python scripts/plot_loss.py --log ${LOG_DIR}/run.log --outdir ./final_plots

# 3. 性能分析
bash scripts/check_disk_type.sh ${DIST_CHECKPOINT_DIR}
```

### 5. 问题排查

```bash
# 1. 检查基础功能
bash scripts/smoke.sh > smoke_test.log 2>&1

# 2. 验证特定组件
python scripts/verify_gqa.py --stage pretrain_base --model-name moe_250m_600m

# 3. 测试优化器
bash scripts/test_optimizers/test_deepspeed_optimizers.sh --log-dir debug_optimizers
```