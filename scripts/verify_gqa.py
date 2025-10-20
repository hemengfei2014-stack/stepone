#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证通过 config.py 的全局 Attention 默认值控制的 GQA 是否正确生效：
- 统一使用全局注意力配置（GQA/MQA/MHA 实现选择）
- 通过 model_registry 构建 ModelConfig，并实例化 LlmModel
- 执行一次前向（含 use_cache=True），断言 KVCache 头数为 num_key_value_heads
- 打印分组信息与期望的 KV 缓存节省比例

运行示例：
  python scripts/verify_gqa.py --stage pretrain_base --seq 8 --batch 2

可选：
  --dtype bf16|fp16|fp32
"""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch

from llm_model.model_registry import get_model_config_by_name
from llm_model.llm_model import LlmModel

def get_stage_config(stage: str):
    from config import TRAINING_STAGES_CONFIG  # 轻量导入纯配置
    if stage not in TRAINING_STAGES_CONFIG:
        raise ValueError(f"Unknown stage: {stage}")
    return TRAINING_STAGES_CONFIG[stage]

def get_pos_kwargs(stage_config: dict):
    try:
        from llm_model.config.utils import get_pos_kwargs_from_stage_config  # 带默认值回退
        return get_pos_kwargs_from_stage_config(stage_config)
    except Exception as e:
        raise RuntimeError(f"Failed to extract pos kwargs: {e}")

def parse_dtype(s: str):
    s = s.lower()
    if s == 'bf16':
        return torch.bfloat16
    if s == 'fp16':
        return torch.float16
    if s == 'fp32':
        return torch.float32
    raise ValueError(f"Unsupported dtype: {s}")

def main():
    parser = argparse.ArgumentParser(description="Verify config-driven GQA wiring and KVCache heads")
    parser.add_argument('--stage', type=str, default='pretrain_base', help='training stage in TRAINING_STAGES_CONFIG')
    parser.add_argument('--seq', type=int, default=8, help='sequence length for a quick forward pass')
    parser.add_argument('--batch', type=int, default=2, help='batch size for the forward pass')
    parser.add_argument('--dtype', type=str, default='fp32', help='bf16|fp16|fp32')
    args = parser.parse_args()

    stage_config = get_stage_config(args.stage)
    pos_kwargs = get_pos_kwargs(stage_config)
    model_cfg = get_model_config_by_name(stage_config['model_name'], **pos_kwargs, stage_config=stage_config)

    Nh = int(model_cfg.num_attention_heads)
    Nkv = int(model_cfg.num_key_value_heads or Nh)
    head_dim = int(model_cfg.hidden_size) // Nh
    groups = Nh // Nkv
    kv_ratio = Nkv / Nh

    print(f"Model heads: Q={Nh}, KV={Nkv}, groups={groups}, head_dim={head_dim}")
    print(f"Expected KV cache saving vs MHA: ~{(1 - kv_ratio) * 100:.1f}%")

    # 快速前向：构造随机输入
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = parse_dtype(args.dtype)
    torch.manual_seed(0)

    model = LlmModel(model_cfg).to(device)
    input_ids = torch.randint(0, model_cfg.vocab_size, (args.batch, args.seq), device=device)

    out = model(
        input_ids=input_ids,
        attention_mask=None,
        doc_boundary_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=True,
        logits_to_keep=0,
    )

    # 断言 KVCache 头维度与 num_key_value_heads 一致
    cache = out['past_key_values']
    assert cache is not None, "KVCache should be returned when use_cache=True"
    assert len(cache.key_cache) > 0, "KVCache.key_cache should contain entries"
    k0 = cache.key_cache[0]
    v0 = cache.value_cache[0]
    # k0/v0 shape: (batch, num_key_value_heads, total_seq_len, head_dim)
    assert k0.shape[1] == Nkv, f"KVCache key heads mismatch: got {k0.shape[1]} vs expected {Nkv}"
    assert v0.shape[1] == Nkv, f"KVCache value heads mismatch: got {v0.shape[1]} vs expected {Nkv}"
    print("KVCache heads check: PASSED")

    # 简单前向与 logits 一致性（仅检查形状）
    logits = out['logits']
    assert logits.shape == (args.batch, args.seq, model_cfg.vocab_size), (
        f"Logits shape mismatch: {logits.shape} vs {(args.batch, args.seq, model_cfg.vocab_size)}"
    )
    print("Forward shape check: PASSED")

    print("\nGQA verification completed successfully.")

if __name__ == '__main__':
    main()