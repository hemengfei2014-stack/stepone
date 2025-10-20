"""
模型配置辅助工具模块：提供配置相关的逻辑函数。

本模块提供两个与配置相关但含有逻辑的辅助函数，供运行期调用：
- get_pos_kwargs_from_stage_config: 从阶段配置提取位置编码 gating 参数，并应用全局默认值回退。
- get_rope_params_for_context: 根据全局单阶段配置，生成 RoPE 相关参数。

这样可以让 config.py 保持为纯配置（常量与字典），避免出现函数。
"""

from __future__ import annotations
from typing import Dict, Tuple, Optional, List

try:
    # 运行时轻量导入纯配置常量（模块化结构）
    from config import MODEL_CONFIG
except Exception:
    raise ImportError("Failed to import MODEL_CONFIG from config.py. Please check config.py.")


def get_pos_kwargs_from_stage_config(stage_config: Dict) -> Dict:
    """提取位置编码 gating 参数，并应用全局默认值回退。

    返回字段与 utils.py 原实现保持一致：
    - pos_encoding_type
    - nope_stride
    - nope_start_layer
    - nope_layers
    """
    defaults = MODEL_CONFIG.get('position_encoding', {}).get('global_defaults', {})
    return {
        'pos_encoding_type': stage_config.get('pos_encoding_type', defaults.get('pos_encoding_type')),
        'nope_stride': stage_config.get('nope_stride', defaults.get('nope_stride')),
        'nope_start_layer': stage_config.get('nope_start_layer', defaults.get('nope_start_layer')),
        'nope_layers': stage_config.get('nope_layers', defaults.get('nope_layers')),
    }


def get_rope_params_for_context(stage_config: Optional[Dict] = None) -> Tuple[int, Optional[int], str]:
    """返回 RoPE 参数三元组：(max_position_embeddings, original_max_position_embeddings, rope_type)。

    优先使用每个训练阶段的覆盖配置（若提供），否则使用全局 MODEL_CONFIG['context_extension']。

    - 当 rope_type ∈ {yarn, dynamic} 时，original_max_position_embeddings 生效；否则置为 None。
    """
    override = None
    if stage_config and isinstance(stage_config.get('context_extension'), dict):
        override = stage_config['context_extension']

    source = override if override is not None else MODEL_CONFIG.get('context_extension', {})

    rope_type = source.get('rope_type', MODEL_CONFIG.get('context_extension', {}).get('rope_type', 'default'))
    mpos = source.get('max_position_embeddings', MODEL_CONFIG.get('context_extension', {}).get('max_position_embeddings', 512))
    original_mpos = source.get('original_max_position_embeddings', MODEL_CONFIG.get('context_extension', {}).get('original_max_position_embeddings', None))

    if rope_type not in ('yarn', 'dynamic'):
        original_mpos = None

    return mpos, original_mpos, rope_type