# 新的模块化导入
from .models import LlmModel, VlmModel, DecoderLayer as LlmDecoderLayer
from .config import Config as ModelConfig, RoPEConfig, MoEConfig, VLMConfig
from .components import KVCache

# 为了向后兼容，也提供直接从子模块导入的路径
from . import models
from . import config
from . import components

# 向后兼容：旧的导入路径
# 添加这些到模块的命名空间，以便旧的导入路径能够工作
import sys
import types

def _add_legacy_imports():
    """添加旧的导入路径以保持向后兼容性"""
    current_module = sys.modules[__name__]

    # 添加旧的模块引用
    sys.modules['llm_model.model_config'] = config
    sys.modules['llm_model.model_registry'] = config
    sys.modules['llm_model.llm_model'] = models
    sys.modules['llm_model.vlm_model'] = models
    sys.modules['llm_model.kv_cache'] = components
    sys.modules['llm_model.attention_masks'] = components
    sys.modules['llm_model.sparse_moe'] = components
    sys.modules['llm_model.rope'] = components

    # 添加旧的类引用
    current_module.model_config = config
    current_module.model_registry = config
    current_module.llm_model = models
    current_module.vlm_model = models
    current_module.kv_cache = components
    current_module.attention_masks = components
    current_module.sparse_moe = components
    current_module.rope = components

_add_legacy_imports()
