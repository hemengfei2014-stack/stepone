"""
Mixture-of-Experts (MoE) 组件说明（DeepSeek 风格）

本文件实现了一个路由型 MoE（Mixture-of-Experts）模块，包含：
- MoEGate：根据当前 token 的隐藏向量计算各专家的打分，并选出 top-k 专家及其权重；
- MoE：在前向中依据 gate 的路由结果，将 token 分发到不同专家上计算，再按权重合并输出。

关键概念：
- 路由专家（routed experts）：参与 top-k 选择的专家集合。
- 共享专家（shared experts）：对所有 token 都执行的共享子网络（可选），常用于稳态增强或冗余。
- 负载均衡辅助损失（aux loss）：在训练时鼓励各专家负载更均匀，避免某些专家过载或空闲。

形状约定：
- hidden_states 形状为 [batch_size, seq_len, hidden_size]
- n_routed_experts：可被路由的专家总数
- top_k：每个 token 选择的专家个数（num_experts_per_tok）

举例（top_k=2, n_routed_experts=4）：
- 某 token 的专家概率为 [0.1, 0.6, 0.2, 0.1]，则 top-k 为专家 #1 和 #2；
- 若启用归一化，则权重从 [0.6, 0.2] 归一到 [0.75, 0.25]；
- 该 token 会分别送到专家 #1 与 #2 计算，再用 0.75 与 0.25 加权求和得到最终输出。
"""

import math
from typing import Callable
import torch
from torch import nn
import torch.nn.functional as F
from ..config import Config

# deepseek like MOE, from https://github.com/TechxGenus/Deepseek-Coder-MoE

class MoEGate(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.top_k = config.moe_config.num_experts_per_tok
        self.n_routed_experts = config.moe_config.n_routed_experts

        self.scoring_func = config.moe_config.scoring_func
        self.alpha = config.moe_config.aux_loss_alpha
        self.seq_aux = config.moe_config.seq_aux

        # topk selection algorithm
        self.norm_topk_prob = config.moe_config.norm_topk_prob
        self.gating_dim = config.hidden_size
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        import torch.nn.init as init
        init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        """
        计算 MoE 路由信息（top-k 专家索引与对应权重），并在训练时可选地返回负载均衡辅助损失。

        输入：
        - hidden_states: [B, T, H]

        过程：
        1) 将 [B, T, H] 展平为 [B*T, H]，对每个 token 的隐藏向量做线性打分：
           logits = hidden_states @ W^T，形状为 [B*T, n_routed_experts]。
        2) scoring_func=softmax：对每个 token 的专家打分做 softmax，得到概率分布。
        3) 选择每个 token 的 top-k 专家（索引与概率）。
        4) 可选：若启用 norm_topk_prob 且 top_k>1，则对 top-k 概率归一化，使其和为 1。
        5) 可选：训练模式且 alpha>0.0 时，计算负载均衡辅助损失（见下文）。

        举例：
        - n_routed_experts=4, top_k=2；某 token 概率为 [0.1, 0.6, 0.2, 0.1]。
          topk_idx=[1, 2], topk_weight=[0.6, 0.2]；若归一化，则变为 [0.75, 0.25]。

        负载均衡辅助损失（直观理解）：
        - 目标：让不同专家的被路由次数更均匀，避免某些专家集中处理所有 token。
        - seq_aux=True：以序列维度聚合后计算；seq_aux=False：以全局批次平均概率与频次估算均衡度。

        返回：
        - topk_idx: [B*T, top_k]，每个 token 选择的专家索引
        - topk_weight: [B*T, top_k]，对应的专家权重（概率或归一化概率）
        - aux_loss: 标量或 None，训练时的均衡辅助损失
        """
        bsz, seq_len, h = hidden_states.shape
        ### compute gating score
        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(hidden_states, self.weight, None)

        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'insupportable scoring function for MoE gating: {self.scoring_func}')

        ### select top-k experts
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

        ### norm gate to sum 1
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        ### expert-level computation auxiliary loss
        if self.training and self.alpha > 0.0:
            scores_for_aux = scores
            aux_topk = self.top_k
            # always compute aux loss based on the naive greedy topk method
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
            if self.seq_aux:
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)
                ce.scatter_add_(1, topk_idx_for_aux_loss,
                                torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device)).div_(
                    seq_len * aux_topk / self.n_routed_experts)
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
            else:
                mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
                ce = mask_ce.float().mean(0)
                Pi = scores_for_aux.mean(0)
                fi = ce * self.n_routed_experts
                aux_loss = (Pi * fi).sum() * self.alpha
        else:
            aux_loss = None

        return topk_idx, topk_weight, aux_loss


class MoE(nn.Module):
    """
    A mixed expert module containing shared experts.

    该模块在 gate 的指导下，将 token 路由到若干专家进行并行计算，并按权重聚合结果。
    可选的 shared_experts 会对所有 token 运行一次并与路由结果相加。

    训练与推理的差异：
    - 训练（self.training=True）：直接按 token 的 top-k 路由重复并发给对应专家，再按权重合并。
    - 推理（no_grad）：使用 moe_infer，分专家批处理 + scatter 回写，提升效率与兼容性。
    """

    def __init__(self, config: Config, layer: Callable):
        super().__init__()
        self.config = config
        self.num_experts_per_tok = config.moe_config.num_experts_per_tok
        self.experts = nn.ModuleList([
            layer(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.moe_config.n_routed_experts)
        ])

        self.gate = MoEGate(config)

        if config.moe_config.n_shared_experts is not None:
            intermediate_size = config.moe_intermediate_size * config.moe_config.n_shared_experts
            self.shared_experts = layer(config, intermediate_size=intermediate_size)

        self.support_scatter_reduce_ = True

    def forward(self, hidden_states):
        """
        输入：
        - hidden_states: [B, T, H]

        步骤：
        1) 通过 MoEGate 获得每个 token 的 top-k 专家索引与权重（以及可能的 aux_loss）。
        2) 训练模式：将 token 按 top_k 次数复制（repeat_interleave），分别送到对应专家；
           对每个 token 聚合专家输出（加权求和），恢复成 [B, T, H]。
        3) 推理模式：调用 moe_infer，按专家归档计算，再 scatter 回到原始 token 位置。
        4) 若存在 shared_experts，则与其输出相加作为最终结果。

        返回：
        - y: [B, T, H]，MoE 合并后的输出
        - aux_loss: 训练时的负载均衡辅助损失（或 None）

        举例（top_k=2）：
        - 一个 token 被路由到专家 #1 和 #3，权重 [0.7, 0.3]；
          先分别计算 expert1(x) 与 expert3(x)，再按 0.7 与 0.3 加权求和得到该 token 的输出。
        """
        identity = hidden_states
        orig_shape = hidden_states.shape
        topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        flat_topk_idx = topk_idx.view(-1)

        if self.training:
            hidden_states = hidden_states.repeat_interleave(self.num_experts_per_tok, dim=0)
            y = torch.empty_like(hidden_states)
            for i, expert in enumerate(self.experts):
                y[flat_topk_idx == i] = expert(hidden_states[flat_topk_idx == i]).to(y.dtype)
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.view(*orig_shape)
        else:
            y = self.moe_infer(hidden_states, flat_topk_idx, topk_weight.view(-1, 1)).view(*orig_shape)

        if self.config.moe_config.n_shared_experts is not None:
            y = y + self.shared_experts(identity)

        return y, aux_loss

    @torch.no_grad()
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        """
        推理路径上的高效 MoE 计算：
        - 将 token 依据路由专家分组，逐专家批量计算，再按权重缩放并 scatter 回写到原位置。

        参数：
        - x: [B*T, H] 展平的隐藏状态
        - flat_expert_indices: [B*T*top_k] 展平的专家索引
        - flat_expert_weights: [B*T*top_k, 1] 展平的专家权重

        技术要点：
        - 使用 argsort 对路由结果排序，便于同一专家的 token 连续处理；
        - 优先尝试 `scatter_reduce_`（更高效），在部分设备（如 MPS）不支持时回退到 `scatter_add_`。

        举例：
        - 某 6 个 token 的路由专家索引为 [1,1,2,0,2,1]（按 top-k 展平后），
          将它们按专家分组为 expert#0: [token3], expert#1: [token0, token1, token5], expert#2: [token2, token4]。
          分别计算后按权重缩放，并 scatter 到 expert_cache 的对应 token 位置进行累加。
        """
        expert_cache = torch.zeros_like(x)
        idxs = flat_expert_indices.argsort()
        tokens_per_expert = flat_expert_indices.bincount().cpu().numpy().cumsum(0)
        token_idxs = idxs // self.num_experts_per_tok

        for i, end_idx in enumerate(tokens_per_expert):
            start_idx = 0 if i == 0 else tokens_per_expert[i - 1]
            if start_idx == end_idx:
                continue

            expert = self.experts[i]
            exp_token_idx = token_idxs[start_idx:end_idx]
            expert_tokens = x[exp_token_idx]
            expert_out = expert(expert_tokens).to(expert_cache.dtype)
            expert_out.mul_(flat_expert_weights[idxs[start_idx:end_idx]])

            # NotImplementedError: The operator 'aten::scatter_reduce.two_out' is not currently implemented for the MPS dev
            if self.support_scatter_reduce_:
                try:
                    expert_cache.scatter_reduce_(0, exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), expert_out, reduce='sum')
                except:
                    expert_cache.scatter_add_(0, exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), expert_out)
                    self.support_scatter_reduce_ = False
            else:
                expert_cache.scatter_add_(0, exp_token_idx.view(-1, 1).repeat(1, x.shape[-1]), expert_out)

        return expert_cache