from typing import Optional, Tuple, List, Dict
from packaging import version

import torch
from torch import nn
import torch.nn.functional as F

from ..config import Config
from ..components.rope import ROPE_INIT_FUNCTIONS, apply_rotary_pos_emb
from ..components.kv_cache import KVCache
from ..components.attention import prepare_decoder_attention_mask
from ..components.moe import MoE


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class MLP(nn.Module):
    def __init__(self, config: Config, intermediate_size: Optional[int] = None):
        super().__init__()
        config_intermediate_size = intermediate_size if intermediate_size else config.intermediate_size

        self.gate_proj = nn.Linear(config.hidden_size, config_intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config_intermediate_size, bias=False)
        self.down_proj = nn.Linear(config_intermediate_size, config.hidden_size, bias=False)
        self.activation = nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        return self.down_proj(self.activation(self.gate_proj(hidden_states)) * self.up_proj(hidden_states))


class RotaryEmbedding(nn.Module):
    def __init__(
        self,
        config: Optional[Config] = None,
        device=None,
    ):
        super().__init__()

        if config is not None and config.rope_config.rope_type is not None:
            self.rope_type = config.rope_config.rope_type
        else:
            self.rope_type = "default"

        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    def _dynamic_frequency_update(self, position_ids, device):
        """
        dynamic RoPE layers should recompute `inv_freq` in the following situations:
        1 - growing beyond the cached sequence length (allow scaling)
        2 - the current sequence length is in the original scale (avoid losing precision with small sequences)
        """
        seq_len = torch.max(position_ids) + 1
        if seq_len > self.max_seq_len_cached:  # growth
            inv_freq, self.attention_scaling = self.rope_init_fn(
                self.config, device, seq_len=seq_len
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)
            self.max_seq_len_cached = seq_len

        if seq_len < self.original_max_seq_len and self.max_seq_len_cached > self.original_max_seq_len:  # reset
            self.register_buffer("inv_freq", self.original_inv_freq, persistent=False)
            self.max_seq_len_cached = self.original_max_seq_len

    @torch.no_grad()
    def forward(self, x, position_ids):
        if "dynamic" == self.rope_type:
            self._dynamic_frequency_update(position_ids, device=x.device)

        # Core RoPE block
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        # Force float32 (see https://github.com/huggingface/transformers/pull/29285)
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()

        # Advanced RoPE types (e.g. yarn) apply a post-processing scaling factor, equivalent to scaling attention
        cos = cos * self.attention_scaling
        sin = sin * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class Attention(nn.Module):
    def __init__(self, config: Config, layer_idx: int):
        """
        注意力层（支持 MHA/MQA/GQA，含可选 SDPA/Flash-Attention 和 RoPE/NoPE/Hybrid 门控）

        设计要点（整体功能）：
        - Q 头数由 `num_attention_heads` 决定；K/V 头数由 `num_key_value_heads` 决定。
          当 K/V 头数小于 Q 头数时（GQA/MQA），会在前向中将 K/V 广播复制到各组，
          与 Q 头数对齐后参与注意力计算。
        - 保证 `num_attention_heads % num_key_value_heads == 0`，从而定义组数 `num_key_value_groups`。
        - 支持两种注意力实现选择：
          * 默认/auto：检测 PyTorch 是否支持 `scaled_dot_product_attention`（SDPA）。
          * 强制 `sdpa` 或 `default`（传统 matmul-softmax-matmul）。
        - 支持可选 Q/K 归一化（RMSNorm），以及可配置的 RoPE/NoPE/Hybrid 位置编码策略。
        """
        super().__init__()
        # 约束：Q 头数必须能被 K/V 头数整除，才能定义明确的分组复制关系
        assert config.num_attention_heads % config.num_key_value_heads == 0

        # 注意力实现选择：auto -> 运行时检测；否则由配置强制指定
        if config.attention_implementation == 'auto':
            # 当 PyTorch 提供 SDPA 接口时可使用其（包含 Flash/MEM-Efficient 后端）
            self.use_sdpa_attention = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        else:
            # 仅当配置为 'sdpa' 时使用 SDPA，否则走默认实现
            self.use_sdpa_attention = config.attention_implementation == 'sdpa'

        # 可选对 Q/K 做 RMSNorm 归一化，有助于稳定性
        self.use_qk_norm = config.use_qk_norm
        # 当前层索引（用于 Hybrid/NoPE 的门控逻辑）
        self.layer_idx = layer_idx
        # NoPE/Hybrid positional gating controls
        # 位置编码类型：'rope'（标准 RoPE）、'nope'（关闭旋转）、'hybrid'（按层/步长门控）
        self.pos_encoding_type = getattr(config.rope_config, 'pos_encoding_type', 'rope')
        # 当 hybrid 时可按 stride/起始层或显式层集合控制是否应用 RoPE
        self.nope_stride = getattr(config.rope_config, 'nope_stride', None)
        self.nope_start_layer = getattr(config.rope_config, 'nope_start_layer', 0)
        self.nope_layers = set(getattr(config.rope_config, 'nope_layers', []) or [])
        
        # 模型主维度与头维度定义
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads                     # Q 头数
        self.head_size = self.hidden_size // self.num_heads             # 每头维度
        self.num_key_value_heads = config.num_key_value_heads           # K/V 头数（可小于 Q 头数）
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads  # 分组复制倍数
        # 注意力缩放系数（与 head_size 相关），用于稳定 softmax 的数值范围
        self.scale = self.head_size ** -0.5

        # 线性投影：Q 使用 num_heads；K/V 使用 num_key_value_heads（GQA/MQA 的关键差异）
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_size, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_size, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_size, bias=False)
        # 输出投影：将所有注意力头拼接后回到 hidden_size
        self.o_proj = nn.Linear(self.num_heads * self.head_size, self.hidden_size, bias=False)
        # 注意力 dropout：训练时在权重上启用，推理时关闭
        self.dropout = nn.Dropout(p=config.attention_dropout)

        if self.use_qk_norm:
            # 每头维度的 RMSNorm，用于 Q/K 的归一化
            self.q_norm = RMSNorm(self.head_size)
            self.k_norm = RMSNorm(self.head_size)

    def _sdpa_kernel(self, enable_flash: bool=True, enable_math: bool=True, enable_mem_efficient: bool=True):
        # 根据 PyTorch 版本选择 SDPA 内核配置 API（2.3 之前/之后差异）
        if version.parse(torch.__version__).release < version.parse("2.3").release:
            return torch.backends.cuda.sdp_kernel(
                enable_flash=enable_flash, enable_math=enable_math, enable_mem_efficient=enable_mem_efficient
            )

        # 汇总启用的后端（Flash/MATH/MEM-EFFICIENT），由上下文选择最优实现
        backends = []
        if enable_flash:
            backends += [torch.nn.attention.SDPBackend.FLASH_ATTENTION]
        if enable_math:
            backends += [torch.nn.attention.SDPBackend.MATH]
        if enable_mem_efficient:
            backends += [torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION]
        return torch.nn.attention.sdpa_kernel(backends)

    def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_values: Optional[KVCache] = None
    ) -> torch.Tensor:
        # 输入形状：hidden_states [batch, seq_len, hidden_size]
        batch, seq_len, _ = hidden_states.shape

        # 线性投影到多头空间
        # Q: [batch, seq_len, num_heads * head_size]
        query_states = self.q_proj(hidden_states)
        # K: [batch, seq_len, num_key_value_heads * head_size]
        key_states = self.k_proj(hidden_states)
        # V: [batch, seq_len, num_key_value_heads * head_size]
        value_states = self.v_proj(hidden_states)

        # 重排为四维：将最后一维拆成 [num_heads, head_size]/[num_kv_heads, head_size]
        # Q: [batch, seq_len, num_heads, head_size]
        # K: [batch, seq_len, num_kv_heads, head_size]
        # V: [batch, seq_len, num_kv_heads, head_size]
        query_states = query_states.reshape(batch, seq_len, -1, self.head_size)
        key_states = key_states.reshape(batch, seq_len, -1, self.head_size)
        value_states = value_states.reshape(batch, seq_len, -1, self.head_size)

        if self.use_qk_norm:
            # 可选对每个头的 Q/K 做 RMSNorm（在 head 维上独立归一化）
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        # 维度换位：将头维提前，便于后续按头并行计算注意力
        # Q: [batch, num_heads, seq_len, head_size]
        # K: [batch, num_kv_heads, seq_len, head_size]
        # V: [batch, num_kv_heads, seq_len, head_size]
        query_states = query_states.permute(0, 2, 1, 3)
        key_states = key_states.permute(0, 2, 1, 3)
        value_states = value_states.permute(0, 2, 1, 3)

        # 位置编码（RoPE）参数：cos/sin 由外层旋转嵌入器计算
        cos, sin = position_embeddings
        # query_states (batch, num_heads, seq_len, head_size)
        # key_states (batch, num_key_value_heads, seq_len, head_size)
        # Apply positional rotation unless NoPE gating skips this layer
        apply_rope = True
        if self.pos_encoding_type == 'nope':
            apply_rope = False
        elif self.pos_encoding_type == 'hybrid':
            # hybrid：按指定层集合或步长/起始层来决定是否应用 RoPE
            if self.nope_layers:
                apply_rope = self.layer_idx not in self.nope_layers
            elif self.nope_stride and self.nope_stride > 0:
                apply_rope = not (
                    (self.layer_idx >= self.nope_start_layer) and
                    ((self.layer_idx - self.nope_start_layer) % self.nope_stride == 0)
                )
            else:
                apply_rope = True

        if apply_rope:
            # 应用 RoPE：对 Q/K 的 head 维进行旋转位置编码
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            # KVCache 追加：沿序列维拼接历史 K/V，实现增量推理
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        if self.num_key_value_heads == 1:
            # key_states value_states (batch, 1, seq_len, head_size)
            # MQA 情况：单个 K/V 头，不需要显式复制（广播在 matmul/SDPA 内隐发生或由后续逻辑处理）
            pass
        else:
            # GQA 情况：K/V 头数小于 Q 头数，需将 K/V 广播复制到各组
            # 先插入一个“组维”（占位维度），形状变为 [batch, num_kv_heads, 1, seq_len, head_size]
            key_states = key_states[:, :, None, :, :]
            value_states = value_states[:, :, None, :, :]
            # 广播复制到每个组：组数 = num_heads // num_kv_heads
            # 得到 [batch, num_kv_heads, num_kv_groups, seq_len, head_size]
            key_states = key_states.expand(
                batch, self.num_key_value_heads, self.num_key_value_groups, key_states.shape[-2], self.head_size
            )
            value_states = value_states.expand(
                batch, self.num_key_value_heads, self.num_key_value_groups, value_states.shape[-2], self.head_size
            )

            # 合并头维：num_heads = num_kv_heads * num_kv_groups，与 Q 头数对齐
            key_states = key_states.reshape(
                batch, self.num_key_value_heads * self.num_key_value_groups, key_states.shape[-2], self.head_size
            )
            value_states = value_states.reshape(
                batch, self.num_key_value_heads * self.num_key_value_groups, value_states.shape[-2], self.head_size
            )
        if self.use_sdpa_attention:
            # SDPA 路径：由 PyTorch 内核选择最优实现（可含 Flash/MEM-Efficient）
            with self._sdpa_kernel():
                # 训练时启用注意力 dropout；推理时置 0
                dropout_p = self.dropout.p if self.training else 0.0
                attn = F.scaled_dot_product_attention(
                    query=query_states,
                    key=key_states,
                    value=value_states,
                    dropout_p=dropout_p,
                    attn_mask=attention_mask
                )
            attn = attn.transpose(1, 2)
        else:
            # (batch, num_heads, q_seq_len, k_seq_len)
            # 经典注意力路径：缩放点积 -> 掩码 -> softmax -> 加权求和
            attn_scores = (self.scale * query_states) @ key_states.transpose(-1, -2)
            if attention_mask is not None:
                attn_scores = attn_scores + attention_mask

            attn_weights = attn_scores.softmax(-1)
            if self.training:
                attn_weights = self.dropout(attn_weights)

            # (batch, num_heads, seq_len, head_size)
            attn = attn_weights @ value_states
            # (batch, seq_len, num_heads, head_size)
            attn = attn.permute(0, 2, 1, 3)

        # 将所有头拼接回 [batch, seq_len, num_heads * head_size]
        attn = attn.reshape(batch, seq_len, -1)

        # 输出全连接，将多头结果映射回隐藏维度
        out = self.o_proj(attn)

        return out


class DecoderLayer(nn.Module):
    def __init__(self, config: Config, layer_idx: int):
        super().__init__()

        self.attn_norm = RMSNorm(config.hidden_size)
        self.attn = Attention(config, layer_idx)

        self.mlp_norm = RMSNorm(config.hidden_size)

        use_moe = (
                config.moe_config
                and config.moe_config.num_experts_per_tok
                and config.moe_config.n_routed_experts
                and config.moe_config.n_shared_experts
                and layer_idx >= config.moe_n_dense_layer
        )

        if use_moe:
            self.mlp = MoE(config=config, layer=MLP)
        else:
            self.mlp = MLP(config)

    def forward(
            self,
            hidden_states: torch.Tensor,
            position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
            attention_mask: Optional[torch.Tensor] = None,
            past_key_values: Optional[KVCache] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        residual = hidden_states
        hidden_states = self.attn(
                      hidden_states=self.attn_norm(hidden_states),
                      position_embeddings=position_embeddings,
                      attention_mask=attention_mask,
                      past_key_values=past_key_values
        )

        hidden_states = hidden_states + residual

        if isinstance(self.mlp, MoE):
            mlp_states, aux_loss = self.mlp(self.mlp_norm(hidden_states))
        else:
            mlp_states = self.mlp(self.mlp_norm(hidden_states))
            aux_loss = None

        hidden_states = mlp_states + hidden_states

        return hidden_states, aux_loss


class LlmModel(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.rotary_emb = RotaryEmbedding(config=config)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(config, idx) for idx in range(config.num_hidden_layers)])

        self.head_norm = RMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.apply(self._init_weights)

        # 权重绑定：将输出头权重与输入嵌入权重共享
        if getattr(config, 'tie_embedding', False):
            self.lm_head.weight = self.embed_tokens.weight
            try:
                tied_ptr_equal = self.lm_head.weight.data_ptr() == self.embed_tokens.weight.data_ptr()
                print(f"[llm_model] tied_embedding enabled={getattr(config, 'tie_embedding', False)}, ptr_equal={tied_ptr_equal}, vocab_size={config.vocab_size}, hidden_size={config.hidden_size}")
            except Exception as e:
                print(f"[llm_model] tied_embedding logging failed: {e}")

    def _init_weights(self, module: nn.Module):
        std = 0.02
        if isinstance(module, nn.Linear):
            # torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()


    def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            doc_boundary_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            past_key_values: Optional[KVCache] = None,
            use_cache: bool = False,
            logits_to_keep: int = 0,
            **kwargs,
    ) -> Dict[str, any]:
        """
        Args:
            input_ids (`torch.Tensor`):
                input tokens
            attention_mask (`torch.Tensor`, *optional*, default is None)
                input mask for ignore padding, shape is (batch, seq_len),
                eg [[true, true, true, false], [true, true, true, true]]
            doc_boundary_mask
                shape is (batch, 1, seq_len, seq_len)
            position_ids
                shape is (batch, seq_len)
            past_key_values (`KVCache`, *optional*, default is None):
                inference key value cache, when use_cache == True, will return KVCache on first forward
            use_cache (`bool`, default is False)
                use KVCache or not
            logits_to_keep: (`int`, default is 0)
                compute logits for the last `logits_to_keep` tokens

        Returns:
            logits
                the model logits output
            past_key_values:
                inference key value cache, when use_cache == True, will return KVCache on first forward
            aux_loss:
                aux loss when use MOE, else None
        """
        batch_size, seq_len = input_ids.shape
        if use_cache and past_key_values is None:
            past_key_values = KVCache()

        # (batch, seq_len, hidden_size)
        # for inference with past_key_values inputs_embeds.shape is (1, 1, hidden_size)
        inputs_embeds = self.get_input_embeddings(
            input_ids,
            attention_mask,
            **kwargs
        )

        # seq_len
        past_seen_tokens = past_key_values.get_seq_len() if past_key_values is not None else 0
        full_seq_len = past_seen_tokens + seq_len

        if position_ids is None:
            position_ids = torch.arange(past_seen_tokens, full_seq_len, device=inputs_embeds.device).unsqueeze(0)

        if attention_mask is None:
            # (batch_size, past_seen_tokens+seq_len)
            # all true, no paddings for mask
            attention_mask = torch.ones(
                (batch_size, full_seq_len), dtype=torch.bool, device=inputs_embeds.device
            )

        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

        # (batch_size, 1, seq_len, past_seen_tokens+seq_len)
        attention_mask = prepare_decoder_attention_mask(
            attention_mask=attention_mask,
            doc_boundary_mask=doc_boundary_mask,
            input_shape=(batch_size, seq_len),
            past_key_values_length=past_seen_tokens,
            dtype=inputs_embeds.dtype,
            device=inputs_embeds.device
        )

        hidden_states = inputs_embeds
        aux_losses: List[torch.Tensor] = []

        for layer in self.layers:
            hidden_states, aux_loss = layer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                past_key_values=past_key_values
            )

            if aux_loss:
                aux_losses.append(aux_loss)

        #  (batch, seq_len, hidden_size)
        hidden_states = self.head_norm(hidden_states)

        slice_indices = slice(-logits_to_keep, None)
        #  (batch, seq_len, vocab_size)
        head = self.lm_head(hidden_states[:, slice_indices, :])
        return {
            'logits': head,
            'past_key_values': past_key_values,
            'aux_loss': None if not aux_losses else sum(aux_losses)
        }

    def get_input_embeddings(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            **kwargs,
    ):
        return self.embed_tokens(input_ids)