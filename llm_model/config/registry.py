# 模型配置注册表和功能处理
from .base import Config as ModelConfig
from .definitions import moe_250m_600m, moe_450m_1b, dense_1b, tiny_100m


# 模型注册表：key为模型标识（激活参数_总参数），value为对应配置函数
# MoE模型命名格式：moe_激活参数_总参数（如：moe_250m_600m 表示总参数600M，激活250M）
# Dense模型命名：直接使用总参数（如：dense_1b 表示总参数1B的Dense模型）
# 微型模型命名：tiny_总参数（如：tiny_100m 表示用于测试的100M小模型）
MODEL_REGISTRY = {
    "moe_250m_600m": moe_250m_600m,  # MoE模型：总参数600M，激活250M
    "moe_450m_1b": moe_450m_1b,      # MoE模型：总参数1B，激活450M
    "dense_1b": dense_1b,            # Dense模型：总参数1B，全部激活
    "tiny_100m": tiny_100m,          # 微型模型：总参数100M，用于测试
}


def get_model_config_by_name(
    name: str,
    pos_encoding_type: str | None = None,
    nope_stride: int | None = None,
    nope_start_layer: int | None = None,
    nope_layers: list[int] | None = None,
    stage_config: dict | None = None,
) -> ModelConfig:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model name: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    cfg = MODEL_REGISTRY[name](
        pos_encoding_type=pos_encoding_type,
        nope_stride=nope_stride,
        nope_start_layer=nope_start_layer,
        nope_layers=nope_layers,
        stage_config=stage_config,
    )

    # -----------------
    # Attention/GQA 全局配置覆盖逻辑
    # 说明：不再从 TRAIN_STAGE_CONFIGS[stage]['attention'] 读取阶段覆盖，统一使用
    # config.py 中的 MODEL_CONFIG['attention']['global_defaults'] 作为全局配置。
    try:
        try:
            from config import MODEL_CONFIG  # 轻量导入纯配置
            ATTENTION_CFG = MODEL_CONFIG.get('attention', {}).get('global_defaults', {})
        except Exception:
            ATTENTION_CFG = {}

        impl = ATTENTION_CFG.get('implementation', None)
        if impl is not None:
            cfg.attention_implementation = impl

        enable_gqa = ATTENTION_CFG.get('enable_gqa', None)
        kv_heads_override = ATTENTION_CFG.get('num_key_value_heads', None)

        Nh = int(cfg.num_attention_heads)
        Nkv = int(cfg.num_key_value_heads or Nh)

        # 应用全局 enable_gqa 与 kv heads 覆盖
        if enable_gqa is True:
            if kv_heads_override is not None:
                Nkv = int(kv_heads_override)
            # 若未提供覆盖，保留模型内置的 Nkv
        elif enable_gqa is False:
            # 关闭 GQA：使用 MHA（K/V 头数 = Q 头数）
            Nkv = Nh
        else:
            # enable_gqa=None：不覆盖；但若显式提供 kv_heads 则尊重
            if kv_heads_override is not None:
                Nkv = int(kv_heads_override)

        # 验证整除约束
        if Nh % Nkv != 0:
            raise ValueError(
                f"Invalid num_key_value_heads={Nkv} for num_attention_heads={Nh}. "
                f"num_attention_heads must be divisible by num_key_value_heads."
            )

        cfg.num_key_value_heads = Nkv
    except Exception as e:
        print(f"[model_registry] attention override failed: {e}")

    # -----------------
    # Embedding/Tied Embedding 全局覆盖逻辑
    # 说明：统一从 config.py 的 MODEL_CONFIG['embedding']['global_defaults'] 控制是否启用权重绑定，避免跨阶段改变模型结构。
    try:
        try:
            from config import MODEL_CONFIG
            EMBED_CFG = MODEL_CONFIG.get('embedding', {}).get('global_defaults', {})
        except Exception:
            EMBED_CFG = {}

        tie_flag = EMBED_CFG.get('tie_embedding', None)
        if tie_flag is not None:
            cfg.tie_embedding = bool(tie_flag)
    except Exception as e:
        print(f"[model_registry] embedding override failed: {e}")

    try:
        rope = cfg.rope_config
        print(
            f"[model_registry] pos_encoding_effective: type={rope.pos_encoding_type}, nope_stride={rope.nope_stride}, "
            f"nope_start_layer={rope.nope_start_layer}, nope_layers={rope.nope_layers}, "
            f"rope_type={rope.rope_type}, max_pos={cfg.max_position_embeddings}, "
            f"original_max_pos={cfg.original_max_position_embeddings}, tie_embedding={getattr(cfg, 'tie_embedding', False)}"
        )
    except Exception as e:
        print(f"[model_registry] pos_encoding logging failed: {e}")

    return cfg


def list_available_models():
    return sorted(MODEL_REGISTRY.keys())