#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
验证 llm_trainer/utils/metrics.py 中 KL 工具函数的正确性与拆分逻辑：
1) 基本性质：非负性；两分布一致时 KL=0；
2) 拆分逻辑：前半（chosen）与后半（rejected）分开计算的均值与手工计算一致；
3) 与旧实现一致性：对比直接在脚本中实现的等价公式，数值一致（容忍极小误差）。
"""

import os
import torch
import torch.nn.functional as F
import importlib.util

# 通过 importlib 加载 metrics 工具
_metrics_path = os.path.join(os.path.dirname(__file__), "..", "llm_trainer", "utils", "metrics.py")
_metrics_path = os.path.abspath(_metrics_path)
spec_m = importlib.util.spec_from_file_location("metrics", _metrics_path)
metrics = importlib.util.module_from_spec(spec_m)
assert spec_m.loader is not None
spec_m.loader.exec_module(metrics)
kl_mean_per_sample = metrics.kl_mean_per_sample
compute_kl_chosen_rejected = metrics.compute_kl_chosen_rejected

# 说明：测试中不依赖 fill_loss_mask 与 TrainerTools，直接采用 labels!=-100 与 attention_mask 构建掩码。


def manual_kl_mean_per_sample(log_policy_probs: torch.Tensor, log_ref_probs: torch.Tensor, loss_masks: torch.Tensor) -> torch.Tensor:
    policy_probs = log_policy_probs.exp()
    kl_per_token = policy_probs * (log_policy_probs - log_ref_probs)
    kl_sum = kl_per_token.sum(dim=-1)
    masked_kl = kl_sum * loss_masks
    denom = torch.clamp(loss_masks.sum(dim=-1), min=1)
    kl_mean = masked_kl.sum(dim=-1) / denom
    return torch.clamp(kl_mean, min=0.0)


def test_kl_basic_properties():
    torch.manual_seed(42)
    B, T, V = 6, 7, 12
    policy_logits = torch.randn(B, T, V)
    ref_logits = torch.randn(B, T, V)
    labels = torch.randint(low=0, high=V, size=(B, T))
    # 模拟 mask_prompt=True：将前两个 token 作为 prompt 区间标记为 -100
    labels[:, :2] = -100
    attention_mask = torch.ones(B, T)

    # teacher-forcing 对齐
    pl_tf = policy_logits[:, :-1, :]
    rf_tf = ref_logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    loss_masks = attention_mask.clone().bool()[:, 1:] & (shifted_labels != -100)

    lp = F.log_softmax(pl_tf, dim=-1)
    lr = F.log_softmax(rf_tf, dim=-1)

    kl_vals = kl_mean_per_sample(lp, lr, loss_masks)
    assert torch.all(kl_vals >= 0), "KL 应为非负"

    # 两分布一致
    kl_zero = kl_mean_per_sample(lp, lp.clone(), loss_masks)
    assert torch.allclose(kl_zero, torch.zeros_like(kl_zero)), "同分布时 KL 应为 0"

    # 与手工实现一致
    kl_manual = manual_kl_mean_per_sample(lp, lr, loss_masks)
    assert torch.allclose(kl_manual, kl_vals, atol=1e-7), "脚本与手工公式不一致"


def test_kl_chosen_rejected_split():
    torch.manual_seed(7)
    B, T, V = 8, 9, 16
    bs_chosen = B // 2

    policy_logits = torch.randn(B, T, V)
    ref_logits = torch.randn(B, T, V)
    labels = torch.randint(low=0, high=V, size=(B, T))
    # 同样模拟 mask_prompt=True 的场景
    labels[:, :2] = -100
    attention_mask = torch.ones(B, T)

    kl_c, kl_r = compute_kl_chosen_rejected(
        policy_logits=policy_logits,
        ref_logits=ref_logits,
        labels=labels,
        attention_mask=attention_mask,
        bs_chosen=bs_chosen,
    )

    # 手工拆分对比
    pl_tf = policy_logits[:, :-1, :]
    rf_tf = ref_logits[:, :-1, :]
    shifted_labels = labels[:, 1:]
    loss_masks = attention_mask.clone().bool()[:, 1:] & (shifted_labels != -100)
    lp = F.log_softmax(pl_tf, dim=-1)
    lr = F.log_softmax(rf_tf, dim=-1)
    kl_all = manual_kl_mean_per_sample(lp, lr, loss_masks)

    kl_c_manual = kl_all[:bs_chosen].mean().item()
    kl_r_manual = kl_all[bs_chosen:].mean().item()

    assert abs(kl_c_manual - kl_c) < 1e-7, "kl_chosen 与手工计算不一致"
    assert abs(kl_r_manual - kl_r) < 1e-7, "kl_rejected 与手工计算不一致"


if __name__ == "__main__":
    test_kl_basic_properties()
    test_kl_chosen_rejected_split()
    print("[OK] KL 工具函数测试通过")