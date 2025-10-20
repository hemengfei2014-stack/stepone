import torch
from typing import List, Optional, Set, Callable
from llm_model import LlmModel, ModelConfig, RoPEConfig


CURRENT_LAYER_IDX: Optional[int] = None


def run_forward_and_capture_rotated_layers(model: LlmModel, input_ids: torch.Tensor):
    rotated_layers: Set[int] = set()

    # Patch llm_model.llm_model.apply_rotary_pos_emb to record layer index when called
    import llm_model.llm_model as llm_mod
    orig_apply = llm_mod.apply_rotary_pos_emb

    def apply_wrapper(q, k, cos, sin):
        if CURRENT_LAYER_IDX is not None:
            rotated_layers.add(CURRENT_LAYER_IDX)
        return orig_apply(q, k, cos, sin)

    llm_mod.apply_rotary_pos_emb = apply_wrapper  # type: ignore

    # Wrap each attention forward to set CURRENT_LAYER_IDX
    def make_wrapped_forward(orig_forward: Callable, idx: int):
        def wrapped_forward(*args, **kwargs):
            global CURRENT_LAYER_IDX
            CURRENT_LAYER_IDX = idx
            try:
                return orig_forward(*args, **kwargs)
            finally:
                CURRENT_LAYER_IDX = None
        return wrapped_forward

    for idx, layer in enumerate(model.layers):
        orig_forward = layer.attn.forward
        layer.attn.forward = make_wrapped_forward(orig_forward, idx)  # type: ignore

    # Run a small forward
    attention_mask = None
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False,
    )

    # Restore original function
    llm_mod.apply_rotary_pos_emb = orig_apply  # type: ignore

    return sorted(rotated_layers), outputs['logits']


def make_small_cfg(
    *,
    pos_encoding_type: str = 'rope',
    nope_stride: Optional[int] = None,
    nope_start_layer: int = 0,
    nope_layers: Optional[List[int]] = None,
):
    return ModelConfig(
        vocab_size=1000,
        hidden_size=512,
        intermediate_size=1024,
        moe_intermediate_size=0,
        moe_n_dense_layer=0,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        max_position_embeddings=512,
        attention_implementation='auto',
        rope_config=RoPEConfig(
            rope_type='default',
            rope_theta=1e6,
            pos_encoding_type=pos_encoding_type,
            nope_stride=nope_stride,
            nope_start_layer=nope_start_layer,
            nope_layers=nope_layers,
        ),
        moe_config=None,
        use_qk_norm=True,
    )


def main():
    torch.manual_seed(0)
    bs, seqlen = 2, 16
    input_ids = torch.randint(0, 100, (bs, seqlen))

    # rope: expect all layers rotated
    model_rope = LlmModel(make_small_cfg(pos_encoding_type='rope'))
    rotated_rope, _ = run_forward_and_capture_rotated_layers(model_rope, input_ids)
    print('rope rotated layers:', rotated_rope)

    # nope: expect none rotated
    model_nope = LlmModel(make_small_cfg(pos_encoding_type='nope'))
    rotated_nope, _ = run_forward_and_capture_rotated_layers(model_nope, input_ids)
    print('nope rotated layers:', rotated_nope)

    # hybrid by stride: skip every 2 layers starting at 0
    model_hybrid_stride = LlmModel(make_small_cfg(pos_encoding_type='hybrid', nope_stride=2, nope_start_layer=0))
    rotated_hybrid_stride, _ = run_forward_and_capture_rotated_layers(model_hybrid_stride, input_ids)
    print('hybrid(stride=2) rotated layers:', rotated_hybrid_stride)

    # hybrid by explicit list: skip 1,3
    model_hybrid_list = LlmModel(make_small_cfg(pos_encoding_type='hybrid', nope_layers=[1, 3]))
    rotated_hybrid_list, _ = run_forward_and_capture_rotated_layers(model_hybrid_list, input_ids)
    print('hybrid(nope_layers=[1,3]) rotated layers:', rotated_hybrid_list)

    # Simple sanity assertions
    assert len(rotated_rope) == len(model_rope.layers), 'rope should rotate all layers'
    assert len(rotated_nope) == 0, 'nope should rotate none'


if __name__ == '__main__':
    main()