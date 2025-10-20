# StepOne 文档

## 项目概述

StepOne 是基于 [Cortex](https://github.com/qibin0506/Cortex) 开源项目进行优化的 LLM 训练框架。在 Cortex 原有架构基础上，进行了大量功能增强和架构改进，为大模型训练提供更丰富、更灵活的解决方案。

## 🚀 基于 Cortex 的主要改进

### 优化器与调度器增强
- **新增现代优化器**：SophiaG、Muon、Adafactor 等高性能优化器
- **学习率调度器**：支持预热、余弦衰减、逆平方根衰减等多种调度策略

### 模型功能扩展
- **位置编码增强**：新增 NoPE 和 Hybrid 混合位置编码
- **词向量绑定**：支持 tie_embedding 参数共享，减少模型参数量

### 对齐训练算法
- **DPO 功能扩展**：支持 APO_zero、APO_down、cDPO_alpha、R-DPO_delta 等前沿算法
- **强化学习**：RL 相关功能正在持续优化升级中

### 训练架构优化
- **专注 DeepSpeed**：强化 DeepSpeed 集成支持，移除 torchrun 依赖
- **代码架构**：提升可扩展性和使用简洁性，提供更友好的 API 接口

## 🎯 StepOne 核心特性

### 模块化设计
- **四大核心模块**：llm_model、llm_trainer、data_pipeline、training
- **清晰架构**：模块解耦，便于扩展和维护

### 完整训练流水线
- **多阶段训练**：预训练、微调、强化学习、对齐训练等完整流程
- **混合专家模型**：MoE 架构支持，提升模型性能和效率
- **模型合并**：基于 MergeKit 的多模型权重融合

### 分布式训练
- **DeepSpeed 深度集成**：ZeRO-1/2/3 优化，支持大规模分布式训练
- **内存优化**：混合精度、梯度累积等优化策略
- **检查点管理**：统一的分布式检查点保存和恢复机制

## 文档导航

### 🚀 快速开始
- **[安装指南](docs/installation.md)** - 环境配置和依赖安装
- **[快速开始](docs/quick-start.md)** - train.sh 脚本使用和完整训练流程
- **[训练指南](docs/training-guide.md)** - 训练阶段详解

### 📖 用户指南
- **[配置说明](docs/configuration.md)** - config.py 配置系统详解
- **[API参考](docs/api-reference.md)** - 核心模块API文档
- **[工具脚本](docs/scripts.md)** - 实用工具脚本说明

## 技术栈

- **深度学习框架**：PyTorch + DeepSpeed
- **模型架构**：Transformer + MoE + RoPE/YaRN
- **训练优化**：ZeRO-1/2/3、混合精度、梯度累积
- **数据处理**：自定义数据管道和分词器
- **工具链**：MergeKit、可视化、验证脚本

---

> **提示**：建议按照文档顺序阅读，从安装指南开始，逐步了解项目的各个功能模块。