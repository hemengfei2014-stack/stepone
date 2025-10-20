# 模型配置定义文件 - 包含纯模型配置定义
from .base import Config as ModelConfig, MoEConfig, RoPEConfig

# 延迟导入以避免循环导入
# from llm_trainer import TrainerTools

# 通过辅助模块集中管理上下文扩展与 RoPE 初始化类型选择，
# 以便不同训练阶段或环境能统一切换。等价于此前的 _rope_params。
try:
    from .utils import get_rope_params_for_context  # 运行时轻量导入
except Exception:
    raise ImportError("config utils or get_rope_params_for_context module not found. Please install it.")


def _get_vocab_size():
    """延迟导入以避免循环导入"""
    try:
        from llm_trainer import TrainerTools
        return TrainerTools().tokenizer.vocab_size
    except Exception:
        raise ImportError("TrainerTools or tokenizer module not found. Please install it.")


def moe_250m_600m(
    pos_encoding_type: str | None = None,
    nope_stride: int | None = None,
    nope_start_layer: int | None = None,
    nope_layers: list[int] | None = None,
    stage_config: dict | None = None,
) -> ModelConfig:
    # MoE模型：总参数约600M，每次前向传播激活约250M参数
    # 架构：8个专家，每次激活2个专家 + 1个共享专家
    # 通过配置函数取得上下文长度与 RoPE 类型（单阶段）
    mpos, original_mpos, rope_type = get_rope_params_for_context(stage_config)
    return ModelConfig(
        vocab_size=_get_vocab_size(),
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
            rope_theta=1e6,
            pos_encoding_type=pos_encoding_type or 'rope',
            nope_stride=nope_stride,
            nope_start_layer=(nope_start_layer or 0),
            nope_layers=nope_layers,
        ),
        moe_config=MoEConfig(
            num_experts_per_tok=2,
            n_routed_experts=8,
            n_shared_experts=1,
            aux_loss_alpha=0.1,
            seq_aux=True,
            norm_topk_prob=True
        ),
    )


def moe_450m_1b(
    pos_encoding_type: str | None = None,
    nope_stride: int | None = None,
    nope_start_layer: int | None = None,
    nope_layers: list[int] | None = None,
    stage_config: dict | None = None,
) -> ModelConfig:
    # MoE模型：总参数约1B，每次前向传播激活约450M参数
    # 架构：6个专家，每次激活2个专家 + 1个共享专家
    mpos, original_mpos, rope_type = get_rope_params_for_context(stage_config)
    return ModelConfig(
        vocab_size=_get_vocab_size(),
        hidden_size=1024,
        intermediate_size=4096,  # dense MLP in MoE blocks
        moe_intermediate_size=1696,  # per-expert width tuned to hit ~1B
        moe_n_dense_layer=2,  # two dense layers inside expert FFN
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=8,
        max_position_embeddings=mpos,
        original_max_position_embeddings=original_mpos,
        attention_implementation='auto',
        rope_config=RoPEConfig(
            rope_type=rope_type,
            rope_theta=1e6,
            pos_encoding_type=pos_encoding_type or 'rope',
            nope_stride=nope_stride,
            nope_start_layer=(nope_start_layer or 0),
            nope_layers=nope_layers,
        ),
        moe_config=MoEConfig(
            num_experts_per_tok=2,  # top-2 gating
            n_routed_experts=6,
            n_shared_experts=1,
            scoring_func='softmax',
            aux_loss_alpha=0.1,
            seq_aux=True,
            norm_topk_prob=True,
        ),
        use_qk_norm=True,
    )


def dense_1b(
    pos_encoding_type: str | None = None,
    nope_stride: int | None = None,
    nope_start_layer: int | None = None,
    nope_layers: list[int] | None = None,
    stage_config: dict | None = None,
) -> ModelConfig:
    # Dense模型：总参数约1B，每次前向传播激活全部参数（非MoE架构）
    # 架构：标准Transformer架构，所有参数都参与计算
    mpos, original_mpos, rope_type = get_rope_params_for_context(stage_config)
    return ModelConfig(
        vocab_size=_get_vocab_size(),
        hidden_size=1536,
        intermediate_size=6400,
        moe_intermediate_size=0,
        moe_n_dense_layer=0,
        num_hidden_layers=24,
        num_attention_heads=24,
        num_key_value_heads=8,
        max_position_embeddings=mpos,
        original_max_position_embeddings=original_mpos,
        attention_implementation='auto',
        rope_config=RoPEConfig(
            rope_type=rope_type,
            rope_theta=1e6,
            pos_encoding_type=pos_encoding_type or 'rope',
            nope_stride=nope_stride,
            nope_start_layer=(nope_start_layer or 0),
            nope_layers=nope_layers,
        ),
        moe_config=None,
        use_qk_norm=True,
    )


def tiny_100m(
    pos_encoding_type: str | None = None,
    nope_stride: int | None = None,
    nope_start_layer: int | None = None,
    nope_layers: list[int] | None = None,
    stage_config: dict | None = None,
) -> ModelConfig:
    # 微型模型：总参数约100M，用于快速测试和原型开发
    # 架构：轻量级Transformer，适合调试和小规模实验
    # 小模型保持固定上下文长度，使用单阶段配置
    mpos, original_mpos, rope_type = get_rope_params_for_context(stage_config)
    return ModelConfig(
        vocab_size=_get_vocab_size(),
        hidden_size=512,
        intermediate_size=1024,
        moe_intermediate_size=-1,
        moe_n_dense_layer=-1,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=mpos,
        original_max_position_embeddings=original_mpos,
        attention_implementation='auto',
        rope_config=RoPEConfig(
            rope_type=rope_type,
            rope_theta=1e6,
            pos_encoding_type=pos_encoding_type or 'rope',
            nope_stride=nope_stride,
            nope_start_layer=(nope_start_layer or 0),
            nope_layers=nope_layers,
        ),
    )