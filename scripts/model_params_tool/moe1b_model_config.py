from llm_model import ModelConfig, RoPEConfig, MoEConfig


def get_config() -> ModelConfig:
    # MoE ~1B tuned for vocab_size=46957
    max_position_embeddings = 4096
    rope_type = 'default'

    return ModelConfig(
        vocab_size=46957,
        hidden_size=1024,
        intermediate_size=4096,  # dense MLP in MoE blocks
        moe_intermediate_size=1696,  # per-expert width tuned to hit ~1B
        moe_n_dense_layer=2,  # two dense layers inside expert FFN
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=8,
        max_position_embeddings=max_position_embeddings,
        original_max_position_embeddings=None,
        attention_implementation='auto',
        rope_config=RoPEConfig(
            rope_type=rope_type,
            rope_theta=1e6,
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