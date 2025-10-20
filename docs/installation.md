# 环境安装指南

## 系统要求

### 硬件要求

- **GPU**：NVIDIA GPU，支持多机多卡训练
  - 多机多卡：8张 L20 GPU（已验证）
  - 单机多卡：4张 L20 GPU（已验证）
  - 建议显存 ≥ 100GB
- **内存**：建议 ≥ 50GB
- **存储**：分布式训练只需要共享存储即可
  - 建议至少 100GB 可用空间
  - 共享存储支持多机训练

### 软件要求

- **操作系统**：Linux（推荐 Ubuntu 20.04+）
  - 已验证环境：Linux 5.15.0-140-generic #150-Ubuntu SMP x86_64 GNU/Linux
- **Python**：3.9+（推荐 3.13.5）
- **CUDA**：11.8+（GPU 训练必需）
  - 已验证版本：CUDA Version 12.4

## 安装步骤

### 1. 克隆项目

```bash
git clone <repository-url>
cd stepone
```

### 2. 创建 Python 环境

```bash
# 使用 conda（推荐）
conda create -n stepone python=3.13.5
conda activate stepone

# 或使用 venv
python -m venv stepone-env
source stepone-env/bin/activate  # Linux
```

### 3. 安装项目依赖

```bash
pip install -r requirements.txt
```

**说明**：requirements.txt 已包含所有必需的依赖包，包括 PyTorch 2.6.0，执行此命令会自动安装所有依赖。

#### requirements.txt 详细说明

```
bottle==0.13.4                 # Web 框架
deepspeed==0.17.6               # 分布式训练框架
huggingface_hub==0.34.4        # HuggingFace Hub 客户端
matplotlib==3.10.7              # 绘图库
modelscope==1.29.2              # 模型仓库
numpy==2.3.4                    # 数值计算
packaging==25.0                 # 包管理工具
pandas==2.3.3                   # 数据分析
PyYAML==6.0.3                   # YAML 解析
safetensors==0.6.2              # 安全张量存储
scikit_learn==1.7.2             # 机器学习工具
torch==2.6.0                    # PyTorch 深度学习框架
torchvision==0.21.0             # PyTorch 计算机视觉
tqdm==4.67.1                    # 进度条
transformers==4.55.2            # HuggingFace transformers 库
waitress==3.0.2                 # WSGI 服务器
```

### 4. 安装 MergeKit（模型合并工具）

MergeKit 用于模型权重合并，需要从源码安装：

```bash
git clone https://github.com/arcee-ai/mergekit.git
cd mergekit
pip install -e .
cd ..
```
