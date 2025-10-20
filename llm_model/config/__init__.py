from .base import RoPEConfig, MoEConfig, Config, VLMConfig
from .registry import (
    moe_250m_600m, moe_450m_1b, dense_1b, tiny_100m,
    MODEL_REGISTRY, get_model_config_by_name, list_available_models
)

# 保持向后兼容性的别名
ModelConfig = Config