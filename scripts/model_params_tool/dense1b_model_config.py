from llm_model import ModelConfig, RoPEConfig, MoEConfig


def get_config() -> ModelConfig:
    # Dense 1B (vocab_size uses the real tokenizer size 46957)
    max_position_embeddings = 4096
    rope_type = 'default'

    return ModelConfig(
        vocab_size=46957,
        hidden_size=1536,
        intermediate_size=6400,
        moe_intermediate_size=0,
        moe_n_dense_layer=0,
        num_hidden_layers=24,
        num_attention_heads=24,
        num_key_value_heads=8,
        max_position_embeddings=max_position_embeddings,
        original_max_position_embeddings=None,
        attention_implementation='auto',
        rope_config=RoPEConfig(
            rope_type=rope_type,
            rope_theta=1e6,
        ),
        moe_config=None,
        use_qk_norm=True,
    )