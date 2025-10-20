# llm-model-pytorch
Implement LLM and VLM model in pytorch, support MoE and RoPE

## 模块化结构

此模块已重构为模块化结构，提供更好的代码组织和可扩展性：

```
llm_model/
├── config/           # 配置管理
│   ├── base.py       # 基础配置类 (ModelConfig, RoPEConfig, MoEConfig, VLMConfig)
│   └── registry.py   # 模型注册器和预设配置
├── models/           # 模型定义
│   ├── llm.py        # LLM 模型实现
│   └── vlm.py        # VLM 模型实现
├── components/       # 核心组件
│   ├── attention.py  # 注意力掩码相关函数
│   ├── moe.py        # MoE (Mixture of Experts) 组件
│   ├── rope.py       # RoPE (Rotary Position Embedding) 实现
│   └── kv_cache.py   # KV 缓存机制
└── README.md
```

## 安装
```python
pip3 install project_llm_model
```

## 快速开始

### 新的模块化导入方式（推荐）

```python
# 导入主要类
from llm_model import LlmModel, VlmModel, ModelConfig, RoPEConfig, MoEConfig, VLMConfig

# 或者从子模块导入
from llm_model.models import LlmModel, VlmModel
from llm_model.config import ModelConfig, RoPEConfig, MoEConfig, VLMConfig
from llm_model.components import KVCache

def get_model_config():
    return ModelConfig(...)

def get_vlm_config():
    return VLMConfig(...)

model = LlmModel(get_model_config())
vlm_model = VlmModel(get_vlm_config())

print(model)
print(vlm_model)
```

### 向后兼容的导入方式

所有旧的导入路径仍然有效：

```python
# 旧的导入方式仍然可以正常工作
from llm_model.model_registry import get_model_config_by_name
from llm_model.model_config import ModelConfig
from llm_model.llm_model import LlmModel
from llm_model.vlm_model import VlmModel
from llm_model.kv_cache import KVCache
```

## LLM ModelConfig 配置说明
|  字段 | 类型 | 解释 |
|  ---- |  ----   | ----  |
| vocab_size | int | 指定使用字典大小 |
| hidden_size | int | 指定模型的hidden size |
| intermediate_size | int | 指定模型中MLP的intermediate size |
| moe_intermediate_size | int | 使用MoE模型时指定专家MLP的intermediate size |
| moe_n_dense_layer | int | 使用MoE模型时指定使用多少MLP层 |
| num_hidden_layers | int | 指定使用几个隐藏层 |
| num_attention_heads | int | 指定attention的头的数量 |
| num_key_value_heads | int | 指定attention的key和value头的数量 |
| max_position_embeddings | int | 配置位置编码的max_position_embeddings |
| original_max_position_embeddings | int | 当使用YaRN时，配置原始的max_position_embeddings |
| attention_dropout | float | attention的Dropout rate |
| attention_implementation | str | attention实现方式，取值：auto\sdpa\default |
| rope_config.rope_type | str | RoPE类型，取值：default\yarn\dynamic |
| rope_config.rope_theta | float | 对所有RoPE生效 |
| rope_config.factor | float | 对除default外所有RoPE生效 |
| rope_config.partial_rotary_factor | 对所有RoPE生效 |
| rope_config.beta_fast | float | 仅对YaRN生效 |
| rope_config.beta_slow | float | 仅对YaRN生效 |
| rope_config.mscale | float | 仅对YaRN生效 |
| rope_config.mscale_all_dim | Option[float] | 仅对YaRN生效 |
| rope_config.attention_factor | Option[Option] | 仅对YaRN生效 |
| rope_config.pos_encoding_type | str | 位置编码应用模式：`rope`（默认，所有层使用RoPE）、`nope`（所有层不使用位置编码）、`hybrid`（按层选择性应用） |
| rope_config.nope_stride | Option[int] | 当 `pos_encoding_type=hybrid` 时按步长跳过：从 `nope_start_layer` 起每隔 `nope_stride` 层跳过 RoPE |
| rope_config.nope_start_layer | int | 与 `nope_stride` 配合使用，表示开始跳过位置编码的层索引（0基） |
| rope_config.nope_layers | Option[List[int]] | 当 `pos_encoding_type=hybrid` 时，显式指定跳过 RoPE 的层列表，优先级高于步长配置 |
| moe_config.num_experts_per_tok | Option[int] | MoE模型每个token选择的专家数 |
| moe_config.n_routed_experts | Option[int] | MoE模型被路由的专家总数 |
| moe_config.n_shared_experts | Option[int] | MoE模型共享专家总数 |
| moe_config.scoring_func | str | 仅支持softmax |
| moe_config.aux_loss_alpha | float | MoE辅助loss系数 |
| moe_config.seq_aux | bool | 是否计算每个单独样本的辅助损失 |
| moe_config.norm_topk_prob | bool | 是否对路由专家的权重进行标准化 |
| use_qk_norm | bool | 是否使用qk norm |


## VLMConfig
VlmConfig 继承自 LLMConfig
|  字段 | 类型 | 解释 |
|  ---- |  ----   | ---- |
| image_tok | int | 指定图像的token id |
| image_size | int | 指定图像的大小 |
| patch_size | int | 指定每个patch的大小 |
| tokens_per_image | int | 指定每个图片占用token个数 |
| vision_hidden_size | int | 指定vision projector的hidden size |
| vision_tower | Callable[[torch.Tensor], torch.Tensor] | 用于指定视觉模型的输出 |



## Demo
``` python
import torch
from llm_model *

def get_model_config():
    # 由全局 MODEL_CONFIG['context_extension'] 决定上下文长度与 RoPE 类型
    from llm_model.config.utils import get_rope_params_for_context
    mpos, original_mpos, rope_type = get_rope_params_for_context()

    return ModelConfig(
        vocab_size=TrainerTools().tokenizer.vocab_size,
        hidden_size=768,
        intermediate_size=2048,
        moe_intermediate_size=1024,
        moe_n_dense_layer=1,
        num_hidden_layers=24,
        num_attention_heads=12,
        num_key_value_heads=4,
        max_position_embeddings=mpos,
        original_max_position_embeddings=original_mpos,
        attention_implementation='auto',
        rope_config=RoPEConfig(
            rope_type=rope_type,
            rope_theta=1e6
        ),
        moe_config=MoEConfig(
            num_experts_per_tok=2,
            n_routed_experts=8,
            n_shared_experts=1,
            aux_loss_alpha=0.1,
            seq_aux=True,
            norm_topk_prob=True
        )
    )


def test_model(test_train=True):
    model: LlmModel = LlmModel(config=get_model_config())
    pad_token_id = 0

    if test_train:
        input_ids = torch.tensor([[1, 2, 3], [2, pad_token_id, pad_token_id]], dtype=torch.long)
        # [[true, true, true], [true, false, false]]
        attention_mask = input_ids != pad_token_id
        logits, _ = model(input_ids, attention_mask=attention_mask)
    else:
        input_ids = torch.ones((1, 3), dtype=torch.long)
        kv_cache: KVCache = None
        model.eval()
        with torch.no_grad():
            for _ in range(10):
                logits, kv_cache = model(input_ids, past_key_values=kv_cache, use_cache=True)
                logits = logits[:, -1, :]
                out_token = logits.argmax(dim=-1, keepdim=True)
                print(out_token)

                input_ids = out_token


if __name__ == '__main__':
    test_model(test_train=True)
```

### 单阶段上下文与位置编码使用示例
```python
from llm_model.model_registry import get_model_config_by_name
from llm_model import LlmModel

# 单阶段：上下文长度与 RoPE 类型由 config.py 的 MODEL_CONFIG['context_extension'] 决定
cfg_single = get_model_config_by_name('small_0.1b', pos_encoding_type='rope')
model_single = LlmModel(cfg_single)
```

说明：
- 当 RoPE 类型为 `yarn/dynamic` 且配置了 `original_max_position_embeddings` 时，会自动推导缩放因子；`default` 不扩展。

### 位置编码应用模式（NoPE/Hybrid）示例
```python
from llm_model.model_registry import get_model_config_by_name
from llm_model import LlmModel

# 默认：所有层应用 RoPE
cfg_rope = get_model_config_by_name('small_0.1b', pos_encoding_type='rope')
model_rope = LlmModel(cfg_rope)

# 全 NoPE：所有层不应用 RoPE
cfg_nope = get_model_config_by_name('small_0.1b', pos_encoding_type='nope')
model_nope = LlmModel(cfg_nope)

# Hybrid（按步长跳过）：从第 0 层开始每隔 2 层跳过 RoPE
cfg_hybrid_stride = get_model_config_by_name('small_0.1b', pos_encoding_type='hybrid', nope_stride=2, nope_start_layer=0)
model_hybrid_stride = LlmModel(cfg_hybrid_stride)

# Hybrid（显式层列表）：跳过第 1、3 层的 RoPE
cfg_hybrid_list = get_model_config_by_name('small_0.1b', pos_encoding_type='hybrid', nope_layers=[1, 3])
model_hybrid_list = LlmModel(cfg_hybrid_list)
```

注意事项：
- `pos_encoding_type='hybrid'` 下，`nope_layers` 的优先级高于 `nope_stride/nope_start_layer`。
- 若切换到 NoPE/Hybrid，仅改变 RoPE 的应用层范围，不改变 `max_position_embeddings`；上下文长度由全局单阶段配置决定。

### 通过 config.py（全局）控制 GQA
- 使用 `config.py` 的 `MODEL_CONFIG['attention']['global_defaults']` 统一控制所有阶段的注意力配置：
  - `enable_gqa`: `True|False|None`（`None` 表示不覆盖模型默认值；`False` 会将 `num_key_value_heads=num_attention_heads` 切换为 MHA）
  - `num_key_value_heads`: 指定 K/V 头数（需满足 `num_attention_heads % num_key_value_heads == 0`）
  - `implementation`: `'auto'|'sdpa'|'default'`（优先级高于模型内部默认值）

示例（启用 GQA 并指定 K/V 头数）：
```python
from config import MODEL_CONFIG
MODEL_CONFIG['attention']['global_defaults'] = {
  'enable_gqa': True,
  'num_key_value_heads': 4,
  'implementation': 'auto',
}
```

验证脚本：
- `python scripts/verify_gqa.py --stage pretrain_base` 会构建模型并执行一次前向，断言 KVCache 的头数与 `num_key_value_heads` 一致，并打印分组信息与预期 KV 缓存节省比例（注意：脚本内部统一应用全局配置）。

### 通过 config.py（全局）控制 Tied Embedding
- 使用 `config.py` 的 `MODEL_CONFIG['embedding']['global_defaults']` 统一控制是否启用输入嵌入与输出头权重共享：
  - `tie_embedding`: `True|False`（默认 `False`）。设置为 `True` 时，`lm_head.weight` 与 `embed_tokens.weight` 共享，减少参数量。

示例（启用 tied embedding）：
```python
from config import MODEL_CONFIG
MODEL_CONFIG['embedding']['global_defaults'] = {
  'tie_embedding': True,
}
```

说明：tied embedding 改变模型结构（参数图），应保持所有训练阶段一致，建议仅通过全局配置管理，不在各阶段单独覆写。
