#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
轻量级测试：
1) 构造包含旧/新两种格式的日志，验证 scripts.plot_loss 的解析与 CSV 导出；
2) 随机 logits 下验证 KL 计算公式的数值性质（非负、同分布时为 0）。
不会依赖训练管线或 deepspeed，仅使用 PyTorch 与本仓库脚本。
"""

import os
import tempfile
from datetime import datetime
import torch

import importlib.util

# 加载 scripts/plot_loss.py 为模块 pl
_plot_path = os.path.join(os.path.dirname(__file__), "plot_loss.py")
spec = importlib.util.spec_from_file_location("pl", _plot_path)
pl = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(pl)


def make_fake_log(path: str):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = []
    # 新格式（包含 kl_chosen/kl_rejected）
    for i in range(5):
        lines.append(f"[{now}] epoch: 0, file: 1/2, batch: {i}/100, loss: {0.5 + i*0.01:.4f}, kl_chosen: {0.10 + i*0.005:.6f}, kl_rejected: {0.08 + i*0.004:.6f}\n")
    # 旧格式（只有 kl_div）
    for i in range(3):
        lines.append(f"[{now}] epoch: 0, file: 1/2, batch: {i}/100, loss: {0.6 + i*0.02:.4f}, kl_div: {0.12 + i*0.006:.6f}\n")
    with open(path, "w") as f:
        f.writelines(lines)


def test_parse_and_csv():
    with tempfile.TemporaryDirectory() as tmpd:
        log_path = os.path.join(tmpd, "log.txt")
        make_fake_log(log_path)

        series = pl.parse_log(log_path)
        assert len(series["steps"]) == 8, "应解析到 8 行日志"

        # 新格式应解析到 kl_chosen/kl_rejected
        assert sum(v is not None for v in series["kl_chosen"]) == 5, "新格式 kl_chosen 计数不匹配"
        assert sum(v is not None for v in series["kl_rejected"]) == 5, "新格式 kl_rejected 计数不匹配"

        # 旧格式应解析到 kl_div
        assert sum(v is not None for v in series["kl_divs"]) == 3, "旧格式 kl_div 计数不匹配"

        # 导出 CSV 并检查列
        out_csv = os.path.join(tmpd, "loss_series.csv")
        pl.save_csv(series, out_csv)
        with open(out_csv, "r") as f:
            header = f.readline().strip()
            assert header == "step,epoch,file_idx,batch,timestamp,loss,kl_div,kl_chosen,kl_rejected", "CSV 表头不匹配"
        print("[OK] 日志解析与 CSV 导出通过")


def kl_from_logprobs(log_policy_probs: torch.Tensor, log_ref_probs: torch.Tensor, loss_masks: torch.Tensor) -> torch.Tensor:
    policy_probs = log_policy_probs.exp()
    kl_per_token = policy_probs * (log_policy_probs - log_ref_probs)
    kl_sum = kl_per_token.sum(dim=-1)
    masked_kl = kl_sum * loss_masks
    denom = torch.clamp(loss_masks.sum(dim=-1), min=1)
    kl_mean = masked_kl.sum(dim=-1) / denom
    return torch.clamp(kl_mean, min=0.0)


def test_kl_properties():
    torch.manual_seed(0)
    B, T, V = 4, 6, 10
    policy_logits = torch.randn(B, T, V)
    ref_logits = torch.randn(B, T, V)

    # teacher-forcing 对齐（与训练中一致）
    policy_logits_tf = policy_logits[:, :-1, :]
    ref_logits_tf = ref_logits[:, :-1, :]

    log_policy_probs = torch.log_softmax(policy_logits_tf, dim=-1)
    log_ref_probs = torch.log_softmax(ref_logits_tf, dim=-1)

    # 随机掩码（模拟有效 token），至少保留一个 token 以避免除零
    loss_masks = torch.randint(0, 2, (B, T-1), dtype=torch.float)
    if loss_masks.sum() == 0:
        loss_masks[0, 0] = 1

    # 计算 KL
    kl_vals = kl_from_logprobs(log_policy_probs, log_ref_probs, loss_masks)

    # 性质 1：非负
    assert torch.all(kl_vals >= 0), "KL 应为非负"

    # 性质 2：同分布（logits 相等）时 KL=0
    log_ref_probs_eq = log_policy_probs.clone()
    kl_zero = kl_from_logprobs(log_policy_probs, log_ref_probs_eq, loss_masks)
    assert torch.allclose(kl_zero, torch.zeros_like(kl_zero)), "同分布时 KL 应为 0"

    print("[OK] KL 计算性质测试通过")


if __name__ == "__main__":
    test_parse_and_csv()
    test_kl_properties()
    print("All tests passed.")