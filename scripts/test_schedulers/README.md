# 调度器（Schedulers）

本仓库在 `test_deepspeed_schedulers.sh` 与 `deepspeed_lrs.py` 中提供了对 DeepSpeed 原生与 PyTorch 调度器的完整覆盖与说明。

**运行脚本（test_deepspeed_schedulers.sh）**
- 关键参数：
  - `--log-dir`/`-d`：日志输出目录（默认 `log/lrs_v1`）。
  - `--ds-config`/`-c`：DeepSpeed 配置变体（默认 `stage2`）。
  - `--scheduler-type`/`-s`：选择 `all|deepspeed|pytorch`。
  - `--plateau-interval`/`-p`：Plateau 每 N 步评估频率（默认 `500`）。
  - `--gas-mode`/`-m`：梯度累积模式（`auto|manual`，默认 `auto`）。
  - `--gas-steps`/`-g`：手动模式下每次累积的 micro-batch 数（默认 `3`）。
 - 调度器覆盖与调用：
  - 原生：`warmup`、`warmup_decay`、`warmup_cosine`、`onecycle`。
  - PyTorch init-only：`step`、`multistep`、`exponential`、`cosine`、`linear`、`polynomial`、`onecycle`、`cosine_restarts`、`cyclic`、`lambda`。
  - PyTorch needs-extra：`plateau`（支持 `--plateau-eval-interval`）、`sequential`、`chained`。
- 日志输出：每个组合独立文件；汇总写入 `<LOG_DIR>/_summary.txt`。

**训练入口（deepspeed_lrs.py）**
- 选择调度器：
  - 若传入 `--lr-scheduler` 为 DeepSpeed 原生名称（如 `warmup_cosine`），则生成 DS 配置并由引擎每步驱动。
  - 若传入 PyTorch 名称：
    - 提供优化器实例 → 返回调度器对象，由引擎每步自动 `step()`。
    - 未提供优化器 → 返回工厂函数（callable），引擎用其内部优化器构造并驱动。
- 特殊处理：`ReduceLROnPlateau`（Plateau）
  - 识别与管理：工厂函数带 `__is_plateau__` 标记；当检测到 Plateau（实例或工厂）时，改为手动管理，避免引擎无指标的每步 `step()`。
  - 评估频率：支持 `--plateau-eval-interval N`（每 N 步评估）与 epoch 结束评估；针对长 epoch 的 LLM 训练更及时。
  - 指标来源：默认使用 EMA 平滑损失（示例 `ema=0.9*ema+0.1*loss`）；也可替换为验证集度量。
  - 防护参数：`threshold=1e-4`、`cooldown=0`、`min_lr=max(0.0, (lr or 1e-3) * 1e-4)`，避免过早逼近 0。
  - 学习率日志：统一 8 位小数，记录 `step()` 前后变化。

**示例命令**
- 原生余弦：
  - `deepspeed deepspeed_lrs.py --optimizer sophia --lr-scheduler warmup_cosine --ds-config stage2`
- PyTorch 线性：
  - `deepspeed deepspeed_lrs.py --optimizer adam --lr-scheduler linear --ds-config stage2 --total-steps 6000`
- Plateau 每 500 步评估：
  - `deepspeed deepspeed_lrs.py --optimizer adamw --lr-scheduler plateau --ds-config stage2 --plateau-eval-interval 500`
 - 手动 GAS（累积 3 次后更新）：
  - `deepspeed deepspeed_lrs.py --optimizer adam --lr-scheduler cosine --ds-config stage2 --gas-mode manual --gas-steps 3`
- 批量测试：
  - `bash test_deepspeed_schedulers.sh --scheduler-type pytorch --plateau-interval 1000`
 - 批量测试（启用手动 GAS）：
  - `bash test_deepspeed_schedulers.sh --scheduler-type pytorch --ds-config stage2 --gas-mode manual --gas-steps 3`

**实践建议**
- LLM 长 epoch：使用 `--plateau-eval-interval N` 实现批级评估，将 `patience` 视为“评估次数”而非“epoch 数”。
- 阈值与平滑：配合 `threshold` 与 EMA/验证集，减少抖动带来的误判。
- Offload 路径：当使用 `*-cpuopt` 时，优先 DeepSpeed 官方优化器以避免“客户端优化器 + Offload”的异常。

---

## 迁移与整合说明（来自外部项目）
- 本目录由外部项目迁入，现已与本仓库的示例训练入口与日志体系对齐。
- 可与 `scripts/test_optimizers/` 配合使用：先选定优化器，再在不同调度器下观察 LR 曲线与收敛特性。

## 环境准备
- Python 3.9+、PyTorch（建议 GPU 环境）、DeepSpeed（用于原生调度器与 ZeRO/GAS 管理）。
- Transformers（如需 `Adafactor` 等），建议：`pip install transformers`。
- 在仓库根目录运行或设置：`export PYTHONPATH="$(pwd)"`。

## 日志目录结构说明
- DeepSpeed 原生与混合模式：按版本输出到 `log/lrs_v*`；每个组合生成独立 `.log` 文件，汇总写入 `_summary.txt`。
- 纯 PyTorch 模式：输出到 `log/pytorch_only*`（含 `v1..v7`、`*_manual`/`*_auto` 变体），便于对比不同初始化与策略组合；均附带 `_summary.txt`。
- 典型路径示例：
  - `log/lrs_v1/adam_warmup_cosine_stage2.log`
  - `log/pytorch_only_v3/adam_torch-step_stage2.log`

## 梯度累积（GAS）模式说明
- `auto`：由 DeepSpeed 根据 `gradient_accumulation_steps` 与 global batch 自动推进；适合多数场景。
- `manual`：通过 `--gas-steps N` 指定每次优化器更新前的累积次数；便于与纯 PyTorch 行为/日志做精确对齐。
- 对齐建议：在优化器测试与调度器测试之间保持一致的 `total-steps`、`base lr` 与 `gas` 配置，减少变量噪声。

## Plateau 评估策略补充
- 工厂函数带 `__is_plateau__` 标记，触发手动评估与 `step()` 管理；避免无指标的每步 `step()` 导致过度降 lr。
- 指标可替换为验证集度量；默认使用训练损失的 EMA（在长序列/大 batch 下更平滑）。
- 建议将 `patience` 与 `--plateau-eval-interval` 搭配理解为“评估次数 × 间隔步数”的耐心窗口。

## 与优化器的联动与选择
- 原生调度器支持所有由 DeepSpeed 接管的优化器（`FusedAdam/FusedLion/DeepSpeedCPUAdam/...`）。
- 纯 PyTorch 调度器用于客户端优化器时：
  - `Lion`/`SophiaG`/`Adafactor`/`Adam(W)` 均可；需确保优化器实例在调度器创建前已就绪。
- Offload 注意事项：`*-cpuopt` 路径下优先选择官方 CPU 优化器，避免与客户端优化器的状态迁移不兼容。

## 常见问题与排查
- Adafactor 导入：
  - 部分 `transformers` 版本为 `from transformers.optimization import Adafactor`，较新版本也可 `from transformers import Adafactor`；若报错请升级或切换导入路径。
- GAS 日志不对齐：
  - 纯 PyTorch 与 DeepSpeed 在 `auto`/`manual` 下的步进细节不同；若需对齐，请统一为 `manual` 并显式指定 `--gas-steps`。
- Plateau 过早触发：
  - 适当提高 `threshold`、使用更长的 EMA 窗口，或延长 `cooldown`；也可增加 `min_lr` 下限。

## 复现实验与曲线分析建议
- 推荐固定随机种子与总步数，分别在 `warmup_cosine`、`onecycle` 与 `plateau` 下观察：
  - 初期上升阶段的 LR 形状是否符合预期（cosine/onecycle）。
  - 在抖动损失下 Plateau 是否稳定且不过度降 lr。
- 结合 `scripts/plot_lr.py` 与 `scripts/plot_loss.py` 输出曲线 PNG 与 CSV，便于批量对比。

## 命令速查（补充）
- 原生 OneCycle（Lion + stage1-cpuopt）：
  - `deepspeed deepspeed_lrs.py --optimizer lion --lr-scheduler onecycle --ds-config stage1-cpuopt`
- 纯 PyTorch Sequential（Cosine→Linear）：
  - `deepspeed deepspeed_lrs.py --optimizer adam --lr-scheduler chained --total-steps 8000 --ds-config stage2`
