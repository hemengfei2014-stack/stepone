"""
CPU上完整演示：
- 定义两个超小模型结构：DenseToyModel 与 MoeToyModel（均CPU可跑）
- 训练各生成两个不同checkpoint（A/B）并保存为 .safetensors
- 使用 mergekit-pytorch 执行 linear 合并
- 加载并验证合并后的模型可前向

运行：
  1) pip install -r requirements.txt
  2) python scripts/cpu_merge_demo.py

注意：本示例使用超小网络与随机数据，目的仅为打通流程与形状验证。
- 合并优先使用 `MERGEKIT_PYTORCH_BIN` 指定的二进制，否则回退到 PATH 中的 `mergekit-pytorch`，再不满足则使用手工 CPU 线性合并。
"""

import os
import math
from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from safetensors.torch import save_file, load_file

import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from training.model_merging import run_model_merge
import shutil


@dataclass
class DenseConfig:
    vocab_size: int = 64
    d_model: int = 16
    seq_len: int = 8


@dataclass
class MoeConfig:
    vocab_size: int = 64
    d_model: int = 16
    n_experts: int = 2
    seq_len: int = 8


class DenseToyModel(nn.Module):
    def __init__(self, cfg: DenseConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model), nn.ReLU(), nn.Linear(cfg.d_model, cfg.d_model)
        )
        self.classifier = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T] -> logits: [B, vocab]
        h = self.embed(x)  # [B, T, D]
        h = h.mean(dim=1)  # [B, D]
        h = self.mlp(h)    # [B, D]
        logits = self.classifier(h)  # [B, V]
        return logits


class MoeToyModel(nn.Module):
    def __init__(self, cfg: MoeConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # 简化MoE：多个线性专家 + 门控
        self.experts = nn.ModuleList([nn.Linear(cfg.d_model, cfg.d_model) for _ in range(cfg.n_experts)])
        self.gate = nn.Linear(cfg.d_model, cfg.n_experts)
        self.classifier = nn.Linear(cfg.d_model, cfg.vocab_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T] -> logits: [B, vocab]
        h = self.embed(x)           # [B, T, D]
        h = h.mean(dim=1)           # [B, D]
        g = torch.softmax(self.gate(h), dim=-1)  # [B, E]
        # 专家加权输出
        expert_out = 0.0
        for i, expert in enumerate(self.experts):
            eo = expert(h)                # [B, D]
            expert_out = expert_out + g[:, i:i+1] * eo
        logits = self.classifier(expert_out)     # [B, V]
        return logits


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _train_random_cls(model: nn.Module, cfg_seq_len: int, vocab_size: int, steps: int = 20, batch_size: int = 16, lr: float = 1e-2) -> None:
    device = torch.device('cpu')
    model.to(device)
    model.train()
    opt = optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(steps):
        x = torch.randint(0, vocab_size, (batch_size, cfg_seq_len), device=device)
        # 取首token当标签（仅为演示）
        y = x[:, 0].contiguous()
        logits = model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()


def _save_safetensors(model: nn.Module, out_path: str) -> None:
    state = model.state_dict()
    save_file(state, out_path)


def _verify_forward(model: nn.Module, seq_len: int, vocab_size: int) -> Tuple[torch.Tensor, float]:
    device = torch.device('cpu')
    model.to(device); model.eval()
    with torch.no_grad():
        x = torch.randint(0, vocab_size, (4, seq_len), device=device)
        logits = model(x)
        # 简单数值检查：返回logits均值
        mean_val = float(logits.mean().item())
    return logits, mean_val


def demo_dense():
    print("==== Dense 模型：训练A/B并合并 ====")
    cfg = DenseConfig()
    paths = {
        'a_dir': './merge_sources/dense_a',
        'b_dir': './merge_sources/dense_b',
        'merged_dir': './merged_dense'
    }
    _ensure_dir(paths['a_dir']); _ensure_dir(paths['b_dir']); _ensure_dir(paths['merged_dir'])
    a_path = os.path.join(paths['a_dir'], 'model.safetensors')
    b_path = os.path.join(paths['b_dir'], 'model.safetensors')

    # 训练A
    torch.manual_seed(0)
    m_a = DenseToyModel(cfg)
    _train_random_cls(m_a, cfg.seq_len, cfg.vocab_size, steps=20)
    _save_safetensors(m_a, a_path)

    # 训练B
    torch.manual_seed(1)
    m_b = DenseToyModel(cfg)
    _train_random_cls(m_b, cfg.seq_len, cfg.vocab_size, steps=20)
    _save_safetensors(m_b, b_path)

    # 合并（linear）：优先使用mergekit-pytorch，若不可用则降级为手工线性合并
    def _manual_linear_merge(p1: str, w1: float, p2: str, w2: float, out_dir: str):
        sd1 = load_file(p1)
        sd2 = load_file(p2)
        merged = {}
        for k in sd1.keys():
            if k not in sd2:
                raise KeyError(f"Key {k} missing in second state dict")
            t1 = sd1[k].to(torch.float32)
            t2 = sd2[k].to(torch.float32)
            merged[k] = (w1 * t1 + w2 * t2)
        _ensure_dir(out_dir)
        out_path = os.path.join(out_dir, 'model.safetensors')
        save_file(merged, out_path)
        return out_path

    mk = os.environ.get('MERGEKIT_PYTORCH_BIN') or shutil.which('mergekit-pytorch')
    if mk:
        print(f"[info] 使用 mergekit-pytorch: {mk}")
        conf = {
            'driver': 'pytorch',
            'dtype': 'float32',
            'merge_method': 'linear',
            'output_dir': paths['merged_dir'],
            'tokenizer_source': None,
            'allow_crimes': False,
            'base': None,
            'sources': [
                {'name': 'dense_a', 'type': 'pytorch', 'path': a_path, 'weight': 0.6},
                {'name': 'dense_b', 'type': 'pytorch', 'path': b_path, 'weight': 0.4},
            ],
            'parameters': {'normalize': True},
        }
        out_dir = run_model_merge(conf)
        merged_path = os.path.join(out_dir, 'model.safetensors')
    else:
        print("[warn] mergekit-pytorch 不可用，使用手工linear合并（CPU）")
        merged_path = _manual_linear_merge(a_path, 0.6, b_path, 0.4, paths['merged_dir'])

    # 加载合并权重并前向
    m_merged = DenseToyModel(cfg)
    state = load_file(merged_path)
    m_merged.load_state_dict(state, strict=True)
    _, mean_val = _verify_forward(m_merged, cfg.seq_len, cfg.vocab_size)
    print(f"Dense 合并模型前向均值: {mean_val:.6f}")


def demo_moe():
    print("==== MoE 模型：训练A/B并合并 ====")
    cfg = MoeConfig()
    paths = {
        'a_dir': './merge_sources/moe_a',
        'b_dir': './merge_sources/moe_b',
        'merged_dir': './merged_moe'
    }
    _ensure_dir(paths['a_dir']); _ensure_dir(paths['b_dir']); _ensure_dir(paths['merged_dir'])
    a_path = os.path.join(paths['a_dir'], 'model.safetensors')
    b_path = os.path.join(paths['b_dir'], 'model.safetensors')

    # 训练A
    torch.manual_seed(42)
    m_a = MoeToyModel(cfg)
    _train_random_cls(m_a, cfg.seq_len, cfg.vocab_size, steps=20)
    _save_safetensors(m_a, a_path)

    # 训练B
    torch.manual_seed(43)
    m_b = MoeToyModel(cfg)
    _train_random_cls(m_b, cfg.seq_len, cfg.vocab_size, steps=20)
    _save_safetensors(m_b, b_path)

    # 合并（linear）：优先使用mergekit-pytorch，若不可用则降级为手工线性合并
    def _manual_linear_merge(p1: str, w1: float, p2: str, w2: float, out_dir: str):
        sd1 = load_file(p1)
        sd2 = load_file(p2)
        merged = {}
        for k in sd1.keys():
            if k not in sd2:
                raise KeyError(f"Key {k} missing in second state dict")
            t1 = sd1[k].to(torch.float32)
            t2 = sd2[k].to(torch.float32)
            merged[k] = (w1 * t1 + w2 * t2)
        _ensure_dir(out_dir)
        out_path = os.path.join(out_dir, 'model.safetensors')
        save_file(merged, out_path)
        return out_path

    mk = os.environ.get('MERGEKIT_PYTORCH_BIN') or shutil.which('mergekit-pytorch')
    if mk:
        print(f"[info] 使用 mergekit-pytorch: {mk}")
        conf = {
            'driver': 'pytorch',
            'dtype': 'float32',
            'merge_method': 'linear',
            'output_dir': paths['merged_dir'],
            'tokenizer_source': None,
            'allow_crimes': False,
            'base': None,
            'sources': [
                {'name': 'moe_a', 'type': 'pytorch', 'path': a_path, 'weight': 0.5},
                {'name': 'moe_b', 'type': 'pytorch', 'path': b_path, 'weight': 0.5},
            ],
            'parameters': {'normalize': True},
        }
        out_dir = run_model_merge(conf)
        merged_path = os.path.join(out_dir, 'model.safetensors')
    else:
        print("[warn] mergekit-pytorch 不可用，使用手工linear合并（CPU）")
        merged_path = _manual_linear_merge(a_path, 0.5, b_path, 0.5, paths['merged_dir'])

    # 加载合并权重并前向
    m_merged = MoeToyModel(cfg)
    state = load_file(merged_path)
    m_merged.load_state_dict(state, strict=True)
    _, mean_val = _verify_forward(m_merged, cfg.seq_len, cfg.vocab_size)
    print(f"MoE 合并模型前向均值: {mean_val:.6f}")


def main():
    # 统一创建源与临时目录
    _ensure_dir('./merge_sources'); _ensure_dir('./merge_tmp')
    demo_dense()
    demo_moe()
    print("✅ CPU合并演示完成。输出目录：./merged_dense 与 ./merged_moe")


if __name__ == '__main__':
    main()