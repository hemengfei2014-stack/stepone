#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import importlib.util
import json
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Optional, Tuple

# 依赖项目内的 Config 定义
from llm_model.model_config import Config, RoPEConfig, MoEConfig


def _human_bytes(n_bytes: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(n_bytes)
    unit_idx = 0
    while size >= 1024.0 and unit_idx < len(units) - 1:
        size /= 1024.0
        unit_idx += 1
    return f"{size:.2f} {units[unit_idx]}"


def _dtype_to_bytes(dtype: str) -> int:
    dtype = dtype.lower()
    if dtype in ("fp32", "float32"):
        return 4
    if dtype in ("fp16", "float16", "half"):
        return 2
    if dtype in ("bf16", "bfloat16"):
        return 2
    raise ValueError(f"Unsupported dtype: {dtype}. Choose from fp32|fp16|bf16.")


def _safe_get(d: Dict[str, Any], key: str, default=None):
    return d[key] if key in d and d[key] is not None else default


def load_config_from_json(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # 嵌套对象处理
    rope_raw = _safe_get(raw, "rope_config", {})
    moe_raw = _safe_get(raw, "moe_config", None)

    rope_cfg = RoPEConfig(
        rope_type=_safe_get(rope_raw, "rope_type", "default"),
        rope_theta=_safe_get(rope_raw, "rope_theta", 10000.0),
        factor=_safe_get(rope_raw, "factor", 1.0),
        partial_rotary_factor=_safe_get(rope_raw, "partial_rotary_factor", 1.0),
        beta_fast=_safe_get(rope_raw, "beta_fast", 32),
        beta_slow=_safe_get(rope_raw, "beta_slow", 1),
        mscale=_safe_get(rope_raw, "mscale", None),
        mscale_all_dim=_safe_get(rope_raw, "mscale_all_dim", None),
        attention_factor=_safe_get(rope_raw, "attention_factor", None),
    )

    moe_cfg = None
    if moe_raw is not None:
        moe_cfg = MoEConfig(
            num_experts_per_tok=_safe_get(moe_raw, "num_experts_per_tok", None),
            n_routed_experts=_safe_get(moe_raw, "n_routed_experts", None),
            n_shared_experts=_safe_get(moe_raw, "n_shared_experts", None),
            scoring_func=_safe_get(moe_raw, "scoring_func", "softmax"),
            aux_loss_alpha=_safe_get(moe_raw, "aux_loss_alpha", 0.001),
            seq_aux=_safe_get(moe_raw, "seq_aux", True),
            norm_topk_prob=_safe_get(moe_raw, "norm_topk_prob", False),
        )

    cfg = Config(
        vocab_size=raw["vocab_size"],
        hidden_size=raw["hidden_size"],
        intermediate_size=raw["intermediate_size"],
        moe_intermediate_size=raw["moe_intermediate_size"],
        moe_n_dense_layer=raw["moe_n_dense_layer"],
        num_hidden_layers=raw["num_hidden_layers"],
        num_attention_heads=raw["num_attention_heads"],
        num_key_value_heads=_safe_get(raw, "num_key_value_heads", None),
        max_position_embeddings=raw["max_position_embeddings"],
        original_max_position_embeddings=_safe_get(raw, "original_max_position_embeddings", None),
        attention_dropout=_safe_get(raw, "attention_dropout", 0.1),
        attention_implementation=_safe_get(raw, "attention_implementation", "auto"),
        rope_config=rope_cfg,
        moe_config=moe_cfg,
        use_qk_norm=_safe_get(raw, "use_qk_norm", True),
    )
    return cfg


def load_config_from_python(py_path: str, symbol: Optional[str]) -> Config:
    """
    从 Python 文件加载 Config：
    - 若 symbol 提供，优先尝试：
        1) 若 symbol 是函数，调用并要求返回 Config
        2) 若 symbol 是对象，直接取之（应为 Config 实例）
    - 否则，自动尝试 get_config() 或 CONFIG 对象
    """
    spec = importlib.util.spec_from_file_location("dynamic_user_config", py_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import from python file: {py_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore

    def _to_config(obj: Any) -> Config:
        if isinstance(obj, Config):
            return obj
        raise TypeError(f"Loaded object is not Config: {type(obj)}")

    if symbol:
        obj = getattr(module, symbol)
        if callable(obj):
            ret = obj()
            return _to_config(ret)
        return _to_config(obj)

    # fallback 顺序
    if hasattr(module, "get_config"):
        ret = module.get_config()
        return _to_config(ret)
    if hasattr(module, "CONFIG"):
        return _to_config(getattr(module, "CONFIG"))

    raise AttributeError(
        f"No suitable symbol found in {py_path}. Provide --config_symbol or define get_config()/CONFIG."
    )


def compute_param_stats(config: Config, param_dtype: str = "fp32") -> Dict[str, Any]:
    """
    解析公式直接计算参数量，不实例化模型，避免内存消耗。
    """
    H = int(config.hidden_size)
    I = int(config.intermediate_size)
    L = int(config.num_hidden_layers)
    Nh = int(config.num_attention_heads)
    Nkv = int(config.num_key_value_heads or Nh)
    V = int(config.vocab_size)
    head_size = H // Nh
    kv_ratio = Nkv / Nh

    # Embedding 和 LM Head
    emb_params = V * H
    # 若启用 tied embedding，lm_head 与 embed_tokens 权重共享，不额外计入参数量
    tie_emb = bool(getattr(config, 'tie_embedding', False))
    lm_head_params = 0 if tie_emb else (H * V)

    # 每层 Attention 线性层参数
    # q: H*H, k: H*H*kv_ratio, v: H*H*kv_ratio, o: H*H
    attn_linear_per_layer = (2 * H * H) + (2 * H * H * kv_ratio)
    # q/k 归一化（RMSNorm(head_size) 各一个）
    qk_norm_per_layer = (2 * head_size) if config.use_qk_norm else 0
    # 层内前后 RMSNorm(hidden_size) 各一个
    block_norm_per_layer = 2 * H

    # MLP（Dense）
    mlp_dense_per_layer = 3 * H * I

    # MoE（只在 layer_idx >= moe_n_dense_layer 的层里启用）
    num_moe_layers = 0
    moe_gate_per_layer = 0
    moe_experts_per_layer = 0
    moe_shared_per_layer = 0

    if config.moe_config and \
       config.moe_config.num_experts_per_tok and \
       config.moe_config.n_routed_experts and \
       config.moe_config.n_shared_experts is not None:
        num_moe_layers = max(0, L - int(config.moe_n_dense_layer))
        n_routed = int(config.moe_config.n_routed_experts)
        n_shared = int(config.moe_config.n_shared_experts or 0)
        I_moe = int(config.moe_intermediate_size)

        # MoE 门控权重: (n_routed_experts, hidden_size)
        moe_gate_per_layer = n_routed * H
        # 路由专家：每个专家一个 MLP(3*H*I_moe)
        moe_experts_per_layer = n_routed * (3 * H * I_moe)
        # 共享专家：一个 MLP，维度放大为 n_shared 倍
        moe_shared_per_layer = 3 * H * I_moe * n_shared

    # 总计各部分
    attn_total = int(L * (attn_linear_per_layer + qk_norm_per_layer + block_norm_per_layer))  # 注意这里包含了 block 内两个 RMSNorm
    # 但上面把 block_norm_per_layer 放进了 attn_total，不太直观，拆开更清晰：
    attn_linear_total = int(L * attn_linear_per_layer)
    qk_norm_total = int(L * qk_norm_per_layer)
    block_norm_total = int(L * block_norm_per_layer)

    dense_layers = L - num_moe_layers
    mlp_dense_total = int(dense_layers * mlp_dense_per_layer)

    moe_gate_total = int(num_moe_layers * moe_gate_per_layer)
    moe_experts_total = int(num_moe_layers * moe_experts_per_layer)
    moe_shared_total = int(num_moe_layers * moe_shared_per_layer)

    # Head Norm（输出层前的 RMSNorm(hidden_size)）
    head_norm_params = H

    # 汇总
    by_component = {
        "embedding": emb_params,
        "attention_linear_all_layers": attn_linear_total,
        "qk_norm_all_layers": qk_norm_total,
        "block_rmsnorm_all_layers": block_norm_total,
        "mlp_dense_all_layers": mlp_dense_total,
        "moe_gate_all_layers": moe_gate_total,
        "moe_experts_all_layers": moe_experts_total,
        "moe_shared_all_layers": moe_shared_total,
        "head_norm": head_norm_params,
        "lm_head": lm_head_params,
    }

    total_params = sum(by_component.values())

    # 内存估算
    param_bytes = _dtype_to_bytes(param_dtype)
    params_mem = total_params * param_bytes

    # 优化器状态估算（常见两种场景）
    # 1) 状态与参数相同 dtype，Adam 有两组状态（m/v）
    optimizer_states_mem_same_dtype = total_params * param_bytes * 2
    # 2) 状态使用 fp32（常见），则两组状态各 4 字节
    optimizer_states_mem_fp32 = total_params * 4 * 2

    summary = {
        "model_config_summary": {
            "vocab_size": V,
            "hidden_size": H,
            "intermediate_size": I,
            "num_hidden_layers": L,
            "num_attention_heads": Nh,
            "num_key_value_heads": Nkv,
            "max_position_embeddings": int(config.max_position_embeddings),
            "use_qk_norm": bool(config.use_qk_norm),
            "tie_embedding": tie_emb,
            "moe": None if config.moe_config is None else {
                "num_experts_per_tok": int(config.moe_config.num_experts_per_tok or 0),
                "n_routed_experts": int(config.moe_config.n_routed_experts or 0),
                "n_shared_experts": int(config.moe_config.n_shared_experts or 0),
                "moe_intermediate_size": int(config.moe_intermediate_size),
                "moe_n_dense_layer": int(config.moe_n_dense_layer),
                "moe_layers": int(num_moe_layers),
                "dense_layers": int(dense_layers),
            }
        },
        "dtype": param_dtype,
        "total_params": int(total_params),
        "by_component": {k: int(v) for k, v in by_component.items()},
        "per_layer_average": {
            "attention_linear_per_layer": int(attn_linear_per_layer),
            "qk_norm_per_layer": int(qk_norm_per_layer),
            "block_rmsnorm_per_layer": int(block_norm_per_layer),
            "mlp_dense_per_layer": int(mlp_dense_per_layer),
            "moe_gate_per_layer": int(moe_gate_per_layer),
            "moe_experts_per_layer": int(moe_experts_per_layer),
            "moe_shared_per_layer": int(moe_shared_per_layer),
        },
        "memory_estimation": {
            "params_memory": {
                "bytes": int(params_mem),
                "human_readable": _human_bytes(params_mem),
            },
            "optimizer_states_memory_same_dtype": {
                "bytes": int(optimizer_states_mem_same_dtype),
                "human_readable": _human_bytes(optimizer_states_mem_same_dtype),
                "note": "Adam m/v in same dtype as params",
            },
            "optimizer_states_memory_fp32": {
                "bytes": int(optimizer_states_mem_fp32),
                "human_readable": _human_bytes(optimizer_states_mem_fp32),
                "note": "Adam m/v in fp32",
            },
            "total_with_optimizer_same_dtype": {
                "bytes": int(params_mem + optimizer_states_mem_same_dtype),
                "human_readable": _human_bytes(params_mem + optimizer_states_mem_same_dtype),
            },
            "total_with_optimizer_fp32": {
                "bytes": int(params_mem + optimizer_states_mem_fp32),
                "human_readable": _human_bytes(params_mem + optimizer_states_mem_fp32),
            },
            "checkpoint_disk_size": {
                "bytes": int(params_mem),
                "human_readable": _human_bytes(params_mem),
                "note": f"Weights only (no optimizer states), saved in {param_dtype}",
            },
        }
    }

    return summary


def print_json(obj: Any):
    class _Encoder(json.JSONEncoder):
        def default(self, o):
            if is_dataclass(o):
                return asdict(o)
            return super().default(o)

    print(json.dumps(obj, ensure_ascii=False, indent=2, cls=_Encoder))


def main():
    parser = argparse.ArgumentParser(description="Compute model parameter counts from Config (analytical, no instantiation).")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--config_json", type=str, help="Path to a JSON file containing Config fields.")
    group.add_argument("--config_py", type=str, help="Path to a Python file exporting a Config (get_config() or CONFIG, or use --config_symbol).")
    parser.add_argument("--config_symbol", type=str, default=None, help="When using --config_py, the symbol to import (function returning Config or a Config object).")
    parser.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp16", "bf16"], help="Parameter dtype for memory estimation.")
    args = parser.parse_args()

    if args.config_json:
        cfg = load_config_from_json(args.config_json)
    else:
        cfg = load_config_from_python(args.config_py, args.config_symbol)

    stats = compute_param_stats(cfg, param_dtype=args.dtype)
    print_json(stats)


if __name__ == "__main__":
    main()