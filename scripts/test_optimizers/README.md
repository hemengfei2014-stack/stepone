# optimizer

本项目提供两个批量测试脚本，分别面向标准 PyTorch 与 DeepSpeed 环境，便于一次性验证不同优化器与配置组合，并生成统一的日志与汇总结果。

## 脚本总览
- test_pytorch_optimizers.sh：在标准 PyTorch 环境依次运行四个优化器的最小示例，输出训练日志到终端。
- test_deepspeed_optimizers.sh：在 GPU 上使用 DeepSpeed 对多优化器 × 多配置进行批量测试，并为每个组合生成独立日志与测试汇总。

## 标准 PyTorch 批量测试（test_pytorch_optimizers.sh）
- 主要功能：依次执行以下示例脚本并打印训练过程日志：
  - muon_test.py（Muon）
  - adafactor_test.py（Adafactor）
  - lion_test.py（Lion）
  - sophia_test.py（SophiaG）
- 使用的优化器与安装来源（对应原 README 的依赖部分）：
  - Muon（KellerJordan/Muon）：`pip install git+https://github.com/KellerJordan/Muon`
  - Sophia（Liuhong99/Sophia）：本仓库提供 `sophia.py`，或从官方仓库复制 `sophia.py`
  - Lion（lucidrains/lion-pytorch）：`pip install git+https://github.com/lucidrains/lion-pytorch`
  - Adafactor（HuggingFace Transformers）：`pip install transformers`
- 用法：
  - `bash test_pytorch_optimizers.sh`

## DeepSpeed 批量测试（test_deepspeed_optimizers.sh）
- 主要功能：在检测到 GPU 且已安装 DeepSpeed 的环境下，批量运行以下优化器与配置组合，为每个组合生成日志文件，并在最后生成汇总报告。
- 覆盖优化器：`SophiaG`、`Muon`、`Lion`、`Adafactor`、`Adam`、`AdamW`。
- 覆盖配置（变体）：`stage0`、`stage1`、`stage1-cpuopt`、`stage2`、`stage2-cpuopt`、`stage3`、`stage3-cpu`、`stage3-cpuopt`、`bf16`、`fp16`。

### 优化器来源与实现（deepspeed_optimizers.py）
- DeepSpeed 原生管理：
  - `lion`（自动选择 `FusedLion` 或 `DeepSpeedCPULion`，取决于是否启用 `offload_optimizer`）。
  - `adam` / `adamw`（由 DeepSpeed 配置创建；GPU 端可用 `FusedAdam`，CPU Offload 路径使用 `DeepSpeedCPUAdam`，或显式选择 Torch Adam）。
- 客户端优化器（在代码中直接实例化并传入 DeepSpeed）：
  - `SophiaG`（来自本仓库的 `sophia.py`）。
  - `Adafactor`（来自 HuggingFace Transformers）。
- 自定义 / 第三方集成：
  - `Muon`（通过 DeepSpeed 配置的 `optimizer.type = "Muon"` 创建；在 ZeRO-3 路径下不兼容，建议仅用于 `stage0/1/2` 或 `bf16`）。

### 配置变体含义（每项测试对应的具体场景）
- `stage0`：ZeRO-0（不分割优化器状态/梯度/参数），用于基线对比与最简单路径的验证。
- `stage1`：ZeRO-1（分割优化器状态，减少显存占用）；适合多数标准优化器。
- `stage1-cpuopt`：ZeRO-1 + `offload_optimizer` 到 CPU；适合 DeepSpeed 原生 CPU 优化器（如 `DeepSpeedCPUAdam`/`DeepSpeedCPULion`）。
- `stage2`：ZeRO-2（分割梯度与优化器状态），在混合精度下常用；兼顾性能与显存占用。
- `stage2-cpuopt`：ZeRO-2 + `offload_optimizer` 到 CPU；需要使用 DeepSpeed 官方 CPU 优化器以避免客户端优化器 + Offload 的异常。
- `stage3`：ZeRO-3（分割参数 + 梯度 + 优化器状态，最大化显存节省）；与 `Muon` 不兼容。
- `stage3-cpu`：ZeRO-3 + `offload_param` 到 CPU（并 `pin_memory`），进一步降低显存占用。
- `stage3-cpuopt`：ZeRO-3 + `offload_optimizer` 到 CPU；需 DeepSpeed 官方 CPU 优化器。
- `bf16`：前向使用 `bfloat16`（通过 `torch_autocast`），优化器与 ZeRO 默认为 Stage 2；在数值稳定性与性能之间折中，适合大多数优化器。
- `fp16`：启用 DeepSpeed 原生 FP16 引擎（动态损失缩放，默认为 Stage 2），相较 `torch_autocast` 更紧密地与 ZeRO 集成；对数值敏感的优化器需谨慎。
- 日志目录：
  - 默认输出到 `log/v3`。
  - 支持通过命令行指定输出目录：
    - 位置参数：`bash test_deepspeed_optimizers.sh log/v4`
    - 长选项：`bash test_deepspeed_optimizers.sh --log-dir log/v4`
    - 短选项：`bash test_deepspeed_optimizers.sh -d log/v4`
- 日志与汇总：
  - 单个组合日志：`<LOG_DIR>/<optimizer>_<config>.log`
  - 汇总报告：`<LOG_DIR>/_summary.txt`
- 注意事项：
  - DeepSpeed 仅在 GPU 上启用；CPU 环境将不使用 DeepSpeed 引擎。
  - 使用 ZeRO-Offload 时，请在 DeepSpeed 配置中声明优化器类型以使用官方实现（例如 Lion 走 `FusedLion/DeepSpeedCPULion` 路径），避免“客户端优化器 + Offload”的运行时异常。

## 最新结果（来自 log/v4/_summary.txt）
- Date: Wed Oct  1 03:43:28 PM CST 2025
- Total cases: 60
- Successes: 50
- Failures: 10
- Failed cases:
  - `sophia:stage1-cpuopt`
  - `sophia:stage2-cpuopt`
  - `sophia:stage3-cpuopt`
  - `muon:stage3`
  - `muon:stage3-cpu`
  - `muon:stage3-cpuopt`
  - `muon:fp16`
  - `adafactor:stage1-cpuopt`
  - `adafactor:stage2-cpuopt`
  - `adafactor:stage3-cpuopt`

### 详细结果分析（log/v4 测试解读）

#### 成功率统计
本次测试覆盖了 6 个优化器（SophiaG、Muon、Lion、Adafactor、Adam、AdamW）与 10 种配置变体的组合，共计 60 个测试用例。整体成功率为 **83.3%**（50/60），表明大部分优化器与 DeepSpeed 配置组合具有良好的兼容性。

#### 失败模式分析

**1. ZeRO-Offload 兼容性问题（6 个失败案例）**
- 影响优化器：`SophiaG`、`Adafactor`
- 失败配置：所有 `*-cpuopt` 变体（`stage1-cpuopt`、`stage2-cpuopt`、`stage3-cpuopt`）
- 错误类型：`ZeRORuntimeException`
- 根本原因：DeepSpeed 不允许客户端提供的优化器与 ZeRO-Offload 同时使用，要求使用 DeepSpeed 官方 CPU 优化器（如 `DeepSpeedCPUAdam`）或在配置中设置 `"zero_force_ds_cpu_optimizer": false`
- 解决方案：
  - 使用 DeepSpeed 原生优化器（如 `lion`、`adam`、`adamw`）进行 CPU Offload
  - 或在 DS 配置中添加 `"zero_force_ds_cpu_optimizer": false` 强制使用客户端优化器

**2. ZeRO Stage 3 兼容性问题（3 个失败案例）**
- 影响优化器：`Muon`
- 失败配置：所有 Stage 3 变体（`stage3`、`stage3-cpu`、`stage3-cpuopt`）
- 错误类型：`ValueError` / `AssertionError`
- 根本原因：Muon 优化器与 ZeRO Stage 3 的参数分割机制不兼容
- 技术细节：ZeRO-3 会将模型参数分割到不同设备，而 Muon 的实现依赖完整的参数视图
- 解决方案：Muon 仅支持 Stage 0/1/2，建议使用 `stage2` + `bf16` 获得最佳性能

**3. 混合精度数值稳定性问题（1 个失败案例）**
- 影响优化器：`Muon`
- 失败配置：`fp16`
- 错误类型：`Exception: Current loss scale already at minimum - cannot decrease scale anymore`
- 根本原因：FP16 动态损失缩放与 Muon 的梯度更新机制冲突，导致损失缩放因子持续下降至最小值
- 技术分析：Muon 的动量更新可能产生较大的梯度变化，在 FP16 精度下容易触发梯度溢出
- 解决方案：对 Muon 使用 `bf16` 而非 `fp16`，或调整学习率/动量参数

#### 成功配置模式总结

**1. 高兼容性配置**
- `stage0`：所有优化器均成功（6/6），适合基线测试和调试
- `stage1`：除 `*-cpuopt` 外均成功，推荐用于中等规模模型
- `stage2`：除 `*-cpuopt` 外均成功，性能与显存的最佳平衡点
- `bf16`：所有优化器均成功（6/6），推荐的混合精度方案

**2. 优化器特定表现**
- **Adam/AdamW**：完美兼容（10/10），DeepSpeed 原生支持，包括 CPU Offload
- **Lion**：完美兼容（10/10），DeepSpeed 原生支持，性能优异
- **SophiaG**：中等兼容（7/10），在非 Offload 配置下表现良好
- **Adafactor**：中等兼容（7/10），适合内存受限场景，但不支持 CPU Offload
- **Muon**：有限兼容（6/10），仅支持 Stage 0/1/2 和 bf16，不支持 Stage 3 和 fp16

#### 性能观察

从成功的训练日志可以观察到：
- **收敛速度**：Lion 和 Adam 系列在初期损失下降较快
- **数值稳定性**：bf16 配置下所有优化器均表现稳定
- **显存效率**：Stage 2 配置在保持性能的同时有效降低显存占用
- **训练吞吐**：Stage 0 配置训练速度最快，但显存占用最高

#### 推荐配置组合

**生产环境推荐**：
1. `Lion + stage2 + bf16`：性能、稳定性、显存效率的最佳平衡
2. `AdamW + stage2 + bf16`：经典稳定的选择
3. `Adam + stage1-cpuopt`：CPU 内存充足时的高效方案

**实验研究推荐**：
1. `SophiaG + stage2 + bf16`：二阶优化器的探索
2. `Muon + stage2 + bf16`：新型优化器的验证
3. `Adafactor + stage1`：内存受限环境的选择

## 快速开始
- 标准 PyTorch：`bash test_pytorch_optimizers.sh`
- DeepSpeed 批量测试：
  - 默认目录：`bash test_deepspeed_optimizers.sh`
  - 指定目录：`bash test_deepspeed_optimizers.sh log/v4`
 - DeepSpeed 调度器批量测试：
   - 默认：`bash test_deepspeed_schedulers.sh`（默认使用 `stage2` 配置，输出到 `log/lrs_v1`）
   - 指定：`bash test_deepspeed_schedulers.sh --ds-config stage1 --log-dir log/lrs_v2`

## 目录结构（简要）
- deepspeed_optimizers.py：DeepSpeed 训练入口（示例模型与数据、优化器与配置集成）。
- deepspeed_lrs.py：支持 DeepSpeed 原生调度器的训练入口（warmup/warmup_decay/warmup_cosine/onecycle）。
- muon_test.py / adafactor_test.py / lion_test.py / sophia_test.py：标准 PyTorch 最小示例。
- test_deepspeed_optimizers.sh：DeepSpeed 批量测试脚本（可配置日志目录）。
- test_deepspeed_schedulers.sh：DeepSpeed 原生学习率调度器批量测试脚本（可配置日志与 DS 变体）。
- test_pytorch_optimizers.sh：标准 PyTorch 批量测试脚本。
- log/<version>/：批量测试输出目录（各组合日志与 `_summary.txt`）。

---

## 迁移与整合说明（来自外部项目）
- 本目录由外部项目迁入，已适配当前代码库的路径与依赖；无需改动原始测试脚本即可在本项目内直接运行。
- 与本项目其他组件的关系：
  - 示例模型/数据由脚本内自给自足，不依赖训练数据集；只用于优化器与数值稳定性/日志形态的快速验证。
  - 与 `scripts/test_schedulers/` 可联动使用：先用优化器跑通，再对同一优化器在不同调度器上观察 LR 曲线与日志差异。

## 环境准备与依赖建议
- Python 3.9+、PyTorch（建议 GPU 环境）、DeepSpeed（可选，用于批量与 ZeRO 路径）。
- 第三方优化器与库：
  - Muon：`pip install git+https://github.com/KellerJordan/Muon`
  - Lion：`pip install git+https://github.com/lucidrains/lion-pytorch`
  - Transformers（含 Adafactor）：`pip install transformers`
  - Sophia：本仓库已提供 `sophia.py`，或参考官方实现。
- 建议设置：`export PYTHONPATH="$(pwd)"` 在仓库根目录执行脚本，避免导入路径问题。

## 日志与结果汇总文件
- 批量日志按版本分目录存放（示例：`log/v3`、`log/v4`、`log/v5`），每个优化器×配置组合对应一个 `.log` 文件，汇总写入 `_summary.txt`。
- 仓库根目录可能包含历史汇总：
  - `optimizer_test_results.json`、`deepspeed_optimizer_test_results.json`
  - 若存在，表示曾运行过一次集中测试；便于和新一轮 `log/v*/_summary.txt` 对比。
- 学习率曲线与损失曲线可配合 `scripts/plot_lr.py` 与 `scripts/plot_loss.py` 可视化分析。

## 常见问题与排查提示
- ModuleNotFoundError：
  - Muon/Lion 未安装或版本冲突 → 重新安装上述 Git 依赖；优先使用最新 commit。
  - Transformers 版本差异导致 Adafactor 导入失败 → 可尝试 `from transformers import Adafactor` 或升级到较新的 `transformers`（部分版本位于 `transformers.optimization`）。
- ZeRO-3 不兼容：
  - `Muon` 在 ZeRO-3 路径下不兼容 → 改用 `stage0/1/2` 或关闭 ZeRO-3。
- Offload 相关：
  - `*-cpuopt` 变体下必须使用 DeepSpeed 官方 CPU 优化器（如 `DeepSpeedCPUAdam`、`DeepSpeedCPULion`）；避免“客户端优化器 + Offload”的异常。
- 精度与稳定性：
  - `bf16` 通常较稳健；`fp16` 需考虑动态损失缩放与梯度溢出，对新优化器更敏感。

## 复现实验建议
- 先在 `stage0` 上以 `bf16`/`fp32` 跑通，确认损失曲线与参数更新正常。
- 再切换到 `stage2` 并启用 `bf16` 或 DS-FP16，引入更真实的训练路径与显存压力。
- 对比不同优化器的日志（loss 下降速率、步间 LR 变化、是否出现 NaN/Inf），并记录到 `_summary.txt`；必要时输出 `lr.txt` 以便曲线分析。

## 与调度器测试的配合
- 若要在同一模型/数据上观察调度器差异，可切换到 `scripts/test_schedulers/`：
  - `bash test_deepspeed_schedulers.sh --scheduler-type deepspeed --ds-config stage2`
  - 对应优化器使用 `--optimizer <lion|adamw|...>`，并在两侧保持相同的基础学习率与总步数以便可比。

## 结果对齐与日志格式建议
- 统一将关键数值（loss、lr）打印到行首并限制小数位（例如 8 位），便于 grep/统计。
- 批量脚本建议以“优化器:配置”的形式写入 `_summary.txt`，并统计 `Success/Fail` 与失败原因。

