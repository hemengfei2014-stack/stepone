# Data Pipeline

数据管道模块，负责数据文件管理和样本级数据集构建。

## 数据文件数据源

`file_sources.py` 提供了数据文件数据源的抽象接口和具体实现：

- `FileDataset`：抽象基类，定义数据文件访问接口
- `FileDatasetBase`：基础实现类，通过文件名列表提供文件路径访问
- 各种具体数据集类：`PretrainStage0FileDataset`、`PretrainStage1FileDataset` 等

### 使用示例

```python
from data_pipeline.file_sources import PretrainStage0FileDataset

# 创建数据源
file_dataset = PretrainStage0FileDataset()
print(f"数据文件数量: {len(file_dataset)}")
print(f"第一个文件路径: {file_dataset[0]}")
```

### 数据处理工具

`data_utils.py` 提供了数据处理相关的工具函数：

`estimate_data_size` 函数用于估算数据集大小，帮助规划训练步数：

```python
from data_pipeline.file_sources import FileDataset
from data_pipeline.data_utils import estimate_data_size

# 估算预训练数据规模
data_size = estimate_data_size(
    file_dataset=your_file_dataset,
    max_position_embeddings=2048,
    type='pretrain'  # 或 'sft', 'dpo', 'grpo'
)
```

## 样本级数据集

`sample_datasets.py` 提供了样本级数据集的实现：

- `TextDataset`：文本数据集，用于预训练
- `LineByLineTextDataset`：逐行文本数据集，用于SFT
- `DPODataset`：DPO训练数据集
- `GRPORolloutDataset`：GRPO训练数据集

### 使用示例

```python
from data_pipeline.file_sources import PretrainStage0FileDataset
from data_pipeline.sample_datasets import TextDataset

# 创建文件数据源
file_dataset = PretrainStage0FileDataset()

# 创建样本数据集
dataset = TextDataset(
    file_path=file_dataset[0],
    max_length=2048,
    stride=1024
)

print(f"样本数量: {len(dataset)}")
```

## 数据预处理

`process_data.py` 提供数据预处理功能，包括数据清洗、格式转换等。

## 数据下载

`predownload_all_data.sh` 提供数据预下载脚本，用于从 ModelScope 数据集下载训练所需的全部数据文件：

```bash
# 下载 Cortex 训练数据集到 ./data 目录
bash data_pipeline/predownload_all_data.sh
```

该脚本会下载 `qibin0506/cortex-train-data-v2` 数据集的所有文件到本地 `./data` 目录，包含各个训练阶段所需的数据文件。
