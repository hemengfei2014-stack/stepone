#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
KL 监控指标工具函数。

提供在训练过程中记录策略模型与参考模型之间的 KL 散度（token 级）的轻量实现，
并支持直接计算拼接批次（chosen + rejected）的两类样本的 KL 均值，用于日志监控。

设计原则：
- 与训练侧的 teacher-forcing 对齐：用位置 t 的 logits 预测 t+1 的标签；
- 仅统计回答部分/有效 token：使用 `labels != -100` 与 `attention_mask` 共同构建掩码（当 `mask_prompt=True` 时，prompt 已被标记为 -100）；
- 数值稳定：在对数概率空间进行计算并对结果做非负夹紧；
- 轻量与复用：将核心计算抽取为独立函数，避免在训练循环中重复 log-softmax 逻辑拼装。

函数列表：
- kl_mean_per_sample(log_policy_probs, log_ref_probs, loss_masks) -> Tensor[B]
  输入 log-softmax 概率与掩码，计算每条样本的 KL 均值（逐 token 平均）。
- compute_kl_chosen_rejected(policy_logits, ref_logits, labels, attention_mask, bs_chosen) -> (float, float)
  对拼接批次（前 bs_chosen 条为 chosen，后部分为 rejected）计算两类样本各自的 KL 均值。
"""

from typing import Tuple
import torch
import torch.nn.functional as F



def kl_mean_per_sample(
    log_policy_probs: torch.Tensor,
    log_ref_probs: torch.Tensor,
    loss_masks: torch.Tensor,
) -> torch.Tensor:
    """
    基于已计算的 log-softmax 概率与掩码，计算每条样本的 KL 散度均值（逐 token 平均）。

    参数
    - log_policy_probs: [B, T-1, V] 策略模型的 log-softmax 概率
    - log_ref_probs:    [B, T-1, V] 参考模型的 log-softmax 概率
    - loss_masks:       [B, T-1]     有效 token 掩码（True/1 表示参与统计）

    返回
    - kl_mean_per_sample: [B] 每条样本的 KL 均值，数值稳定并保证非负
    """
    # p = softmax(policy_logits) == exp(log_policy_probs)
    policy_probs = log_policy_probs.exp()
    # KL(p||q) = sum_i p_i * (log p_i - log q_i)
    kl_per_token = policy_probs * (log_policy_probs - log_ref_probs)
    kl_sum = kl_per_token.sum(dim=-1)  # [B, T-1]

    masked_kl = kl_sum * loss_masks
    tokens_per_sample = loss_masks.sum(dim=-1)  # [B]

    # 逐样本平均；对无有效 token 的样本返回 0，并夹紧为非负
    denom = torch.clamp(tokens_per_sample, min=1)
    kl_mean_per_sample = masked_kl.sum(dim=-1) / denom
    kl_mean_per_sample = torch.clamp(kl_mean_per_sample, min=0.0)
    return kl_mean_per_sample


def compute_kl_chosen_rejected(
    policy_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
    bs_chosen: int,
) -> Tuple[float, float]:
    """
    计算拼接批次（chosen + rejected）的 KL 监控指标：两类样本的 KL 均值（逐 token 平均）。

    参数
    - policy_logits:   [B, T, V] 策略模型输出 logits（拼接后批次）
    - ref_logits:      [B, T, V] 参考模型输出 logits（与策略模型相同批次）
    - labels:          [B, T]     标签序列（teacher forcing）
    - attention_mask:  [B, T]     注意力掩码（1=有效, 0=padding）
    - bs_chosen:       int         拼接批次中前半部分（chosen）样本数量

    返回
    - (kl_chosen, kl_rejected): 两类样本的 KL 均值（float），适用于训练日志记录

    说明
    - teacher-forcing 对齐：丢弃最后一个位置的 logits，使 logits[:, t] 预测 labels[:, t+1]
    - 掩码：用 `attention_mask.bool()` 与 `labels != -100` 共同构建掩码，并右移与 logits 对齐，仅统计回答位置（当 `mask_prompt=True`）
    - 数值稳定：在 log-softmax 空间计算，并对结果做非负夹紧
    """
    # teacher-forcing 对齐：去掉最后一个位置的 logits
    policy_logits_tf = policy_logits[:, :-1, :]
    ref_logits_tf = ref_logits[:, :-1, :]

    # 统一构建掩码：仅统计有效 token（attention_mask=1）且非忽略位置（labels!=-100），并右移对齐
    shifted_labels = labels[:, 1:]
    loss_masks = attention_mask.clone().bool()[:, 1:] & (shifted_labels != -100)

    # 在对数空间计算概率，避免数值不稳定
    log_policy_probs = F.log_softmax(policy_logits_tf, dim=-1)
    log_ref_probs = F.log_softmax(ref_logits_tf, dim=-1)

    # 每样本 KL 均值
    kl_mean_per_sample_vals = kl_mean_per_sample(
        log_policy_probs=log_policy_probs,
        log_ref_probs=log_ref_probs,
        loss_masks=loss_masks,
    )

    # 前 bs_chosen 条为 chosen，后半部分为 rejected
    kl_chosen = kl_mean_per_sample_vals[:bs_chosen].mean().item()
    kl_rejected = kl_mean_per_sample_vals[bs_chosen:].mean().item()
    return kl_chosen, kl_rejected