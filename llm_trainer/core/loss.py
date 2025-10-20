from typing import List, Optional
import torch
from torch import nn
import torch.nn.functional as F


class LMLoss(nn.Module):
    """
    llm loss
    """
    def __init__(
            self,
            ignore_index: int = -100,
            *,
            critical_tokens: Optional[List[int]] = None,
            critical_alpha: float = 1.0,
            vocab_size: int = 0
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.critical_tokens = critical_tokens
        self.critical_alpha = critical_alpha

        if critical_tokens and vocab_size > 0:
            self.register_buffer('weights', torch.ones(vocab_size))
            # 为关键token设置权重
            self.weights[self.critical_tokens] = critical_alpha


    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # logits shape (batch, seq_len, vocab_size)
        # labels shape (batch, seq_len)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        logits = shift_logits.reshape(-1, logits.shape[-1])
        targets = shift_labels.reshape(-1)

        ce_loss = F.cross_entropy(
            logits,
            targets,
            ignore_index=self.ignore_index,
            weight=self.weights.to(logits.device, dtype=logits.dtype) if self.critical_tokens else None
        )

        # 添加额外惩罚项（可选）
        # if self.critical_tokens:
        #     crit_mask = torch.isin(targets, torch.tensor(self.critical_tokens).to(targets.device))
        #     crit_logits = logits[crit_mask]
        #     crit_targets = targets[crit_mask]
        #     extra_loss = F.cross_entropy(crit_logits, crit_targets, ignore_index=self.ignore_index)
        #     return ce_loss + extra_loss * (self.critical_alpha - 1)  # 增强惩罚

        return ce_loss


class KDLoss(nn.Module):
    """
    Language Model Knowledge Distillation Loss
    https://github.com/OpenRLHF/OpenRLHF/blob/main/openrlhf/models/loss.py#L266
    """
    def __init__(self, ignore_index: int = -100):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        teacher_probs = F.softmax(teacher_logits, dim=-1, dtype=torch.float32)
        inf_mask = torch.isinf(logits)

        logprobs = F.log_softmax(logits, dim=-1, dtype=torch.float32)
        prod_probs = torch.masked_fill(teacher_probs * logprobs, inf_mask, 0)

        x = torch.sum(prod_probs, dim=-1).view(-1)
        mask = (labels != self.ignore_index).int()

        distil_loss = -torch.sum(x * mask.view(-1), dim=0) / torch.sum(mask.view(-1), dim=0)

        return distil_loss


class DPOLoss(nn.Module):
    """
    Direct Preference Optimization (DPO) 及其变体（IPO/cDPO/rDPO）的损失函数。

    用途
    - 标准 DPO：对成对偏好 (chosen, reject) 的边际 logits 进行直接优化，避免显式奖励建模。
    - IPO：使用平方损失（根寻找式）替换 DPO 的 logistic 损失，提升稳定性与可解析性。
    - cDPO（保守 DPO）：在基础损失上叠加保守正则，约束策略相对参考模型的变化幅度，减轻过拟合和不稳定。
    - rDPO（鲁棒 DPO）：使用 Huber 风格惩罚，仅在负边际（选中不如拒绝）时生效，降低噪声/异常值的影响。

    参数说明
    - beta: float
      DPO/IPO 的温度/缩放系数。越大表示对参考分布（或边际）的约束更强。参与 rDPO 的边际缩放。

    - label_smoothing: float
      DPO 的标签平滑系数 ε ∈ [0, 1)。ε=0 恢复原始 DPO；ε>0 则在正/负 logits 的对数似然之间加权，缓和过度自信。

    - ipo: bool
      切换 IPO 变体。启用后基础损失改为平方损失 (logits - 1/(2*beta))^2，rDPO（Huber 惩罚）默认不叠加。

    - cdpo_alpha: float
      保守正则强度。对 |policy_chosen_logps - ref_chosen_logps| 施加 L1 型约束，限制策略相对参考的突变。
      注：cDPO 与 IPO 可叠加，二者互不冲突；该正则独立于 rDPO 的阈值与形式。

    - rdpo_delta: float
      rDPO 的 Huber 阈值 δ。仅在负边际时施加：e = ReLU(-beta*logits)。当 e ≤ δ 时为 0.5*e^2，小误差二次惩罚；
      当 e > δ 时为 δ*(e - 0.5*δ)，大误差线性惩罚。与基础损失正向相加，不替换基础项。

    输入约定（均为 batch 向量）
    - policy_chosen_logps: 策略模型对“选中”答复的 token-log 概率和（或平均后乘长度），由 trainer 侧计算。
    - policy_reject_logps: 策略模型对“拒绝”答复的 token-log 概率和。
    - ref_chosen_logps: 参考模型对“选中”答复的 token-log 概率和。
    - ref_reject_logps: 参考模型对“拒绝”答复的 token-log 概率和。

    公式与行为（简述）
    - 边际：logits = (π_ch - π_rej) - (ref_ch - ref_rej)
    - DPO 基础损失：-(1-ε)·log σ(β·logits) - ε·log σ(-β·logits)
    - IPO 基础损失：(logits - 1/(2·β))^2
    - cDPO：+ α·|π_ch - ref_ch|
    - rDPO：+ Huber(e; δ)，其中 e = ReLU(-β·logits)

    推荐取值（经验范围）
    - beta: 0.1–0.5（参考模型较敏感或易冗长时取小；保守度高时取大）
    - label_smoothing: 0.0–0.05（轻微平滑即可；多数场景 0.0）
    - cdpo_alpha: 0.05–0.2（生产环境建议 0.1 起试，过大将过度保守）
    - rdpo_delta: 0.5–1.0（与 beta 的量级相关；δ 大更鲁棒但收敛可能偏慢）

    重要性质与兼容性说明
    - 允许的损失模式（loss_mode）仅包含：{'dpo', 'ipo', 'apo_down', 'apo_zero'}；否则抛出异常。
    - rDPO（rdpo_delta>0）在除 'ipo' 外的所有模式均可叠加，'ipo' 模式不与 rDPO 组合（实现中显式排除）。
    - cDPO（cdpo_alpha>0）可与所有模式叠加，作为对策略相对参考的保守约束项。
    - label_smoothing 仅在 'dpo' 模式下生效；在 'ipo'、'apo_down'、'apo_zero' 模式下忽略。
    - rDPO 的 Huber 惩罚关于 e 单调不减：e≤δ 时导数为 e，e>δ 时导数为 δ，在 e=δ 处连续且导数一致（δ），不会出现小误差比大误差更大的惩罚。
    - rDPO 只对负边际（选中劣于拒绝）生效，避免削弱正向对齐信号。
    """
    def __init__(
            self,
            beta: float,
            label_smoothing: float = 0.0,
            loss_mode: str = "dpo",
            cdpo_alpha: float = 0.0,
            rdpo_delta: float = 1.0
    ):
        super().__init__()
        self.beta = beta
        self.label_smoothing = label_smoothing
        # 统一的损失模式选择，仅允许 {'dpo','ipo','apo_down','apo_zero'} 四种
        self.loss_mode = (loss_mode or "dpo").lower()
        if self.loss_mode not in {"dpo", "ipo", "apo_down", "apo_zero"}:
            raise ValueError(f"Unsupported loss_mode: {self.loss_mode}. Must be one of 'dpo', 'ipo', 'apo_down', 'apo_zero'.")
        self.cdpo_alpha = cdpo_alpha  # Conservative DPO正则化强度
        self.rdpo_delta = rdpo_delta    # Robust DPO Huber损失阈值

    def forward(
            self,
            policy_chosen_logps: torch.Tensor,
            policy_reject_logps: torch.Tensor,
            ref_chosen_logps: torch.Tensor,
            ref_reject_logps: torch.Tensor
    ) -> torch.Tensor:
        # 计算 DPO 的边际 logits：策略与参考的差异之差
        pi_logratios = policy_chosen_logps - policy_reject_logps
        ref_logratios = ref_chosen_logps - ref_reject_logps
        logits = pi_logratios - ref_logratios

        # 基础损失（由 loss_mode 决定）
        if self.loss_mode == "ipo":
            # 从 IPO 论文和实践中，推荐的 β 范围是：
            # - 安全范围：0.1 - 0.5
            # - 默认起点：0.2 - 0.3
            base_losses = (logits - 1 / (2 * self.beta)) ** 2  # Eq. 17 of https://arxiv.org/pdf/2310.12036v2.pdf
        elif self.loss_mode == "apo_down":
            # APO 原始论文 https://arxiv.org/pdf/2408.06266
            # APO-down (Eq. 8 in APO paper; implementation aligned with TRL)
            # Intent: decrease both chosen and rejected likelihoods when chosen is worse than model default.
            chosen_logratios = policy_chosen_logps - ref_chosen_logps
            rejected_logratios = policy_reject_logps - ref_reject_logps
            losses_chosen = torch.sigmoid(self.beta * chosen_logratios)
            losses_rejected = 1 - torch.sigmoid(self.beta * (chosen_logratios - rejected_logratios))
            base_losses = losses_chosen + losses_rejected
        elif self.loss_mode == "apo_zero":
            # APO-zero (anchored objective). We implement a stable blend using log-ratio modulation:
            # Blend between logistic and exponential components based on the log ratio magnitude.
            # This follows the LRML/DiscoPOP-style formulation and serves as a practical APO-zero variant.
            logits_scaled = self.beta * logits
            log_ratio_modulation = torch.sigmoid(logits_scaled)  # tau=1.0 implicit
            logistic_component = -F.logsigmoid(logits_scaled)
            exp_component = torch.exp(-logits_scaled)
            base_losses = logistic_component * (1 - log_ratio_modulation) + exp_component * log_ratio_modulation
        else:  # dpo
            # Eq. 3 https://ericmitchell.ai/cdpo.pdf; label_smoothing=0 gives original DPO (Eq. 7 of https://arxiv.org/pdf/2305.18290.pdf)
            base_losses = (
                    -F.logsigmoid(self.beta * logits) * (1 - self.label_smoothing)
                    - F.logsigmoid(-self.beta * logits) * self.label_smoothing
            )

        # Conservative DPO正则化项（与 IPO/DPO 均可叠加）
        if self.cdpo_alpha > 0.0:
            # 限制策略变化幅度：|policy_chosen_logps - ref_chosen_logps|
            policy_changes = torch.abs(policy_chosen_logps - ref_chosen_logps)
            regularization = self.cdpo_alpha * policy_changes
            losses = base_losses + regularization
        else:
            losses = base_losses

        # Robust DPO (Huber损失)
        if self.rdpo_delta > 0.0 and self.loss_mode != "ipo":
            # 应用 Huber 风格的附加惩罚，仅在 margin 为负时惩罚（chosen 比 reject 弱）
            # z 为 DPO 的 margin（乘以 beta 缩放）
            z = self.beta * logits
            # 仅对负 margin 生效：e = ReLU(-z)
            neg_margin = F.relu(-z)

            # 标准 Huber: |e|<=delta 时为 0.5*e^2，|e|>delta 时为 delta*(|e| - 0.5*delta)
            mask = neg_margin <= self.rdpo_delta
            robust_penalty = torch.zeros_like(neg_margin)
            if mask.any():
                robust_penalty[mask] = 0.5 * neg_margin[mask] ** 2
            if (~mask).any():
                robust_penalty[~mask] = self.rdpo_delta * (neg_margin[~mask] - 0.5 * self.rdpo_delta)

            # 将鲁棒惩罚正向加到原始损失上，而不是替换或取反
            losses = losses + robust_penalty

        loss = losses.mean()

        # chosen_rewards = self.beta * (policy_chosen_probs - ref_chosen_probs).detach()
        # rejected_rewards = self.beta * (policy_reject_probs - ref_reject_probs).detach()

        return loss


class GRPOLoss(nn.Module):
    def __init__(
            self,
            beta: float,
            clip_eps_low: float,
            clip_eps_high: Optional[float] = None,
            delta: Optional[float] = None,
            importance_sampling_level: str = 'token',
            loss_type: str = 'grpo',
            gen_max_new_tokens: Optional[float] = None
    ):
        super().__init__()

        self.beta = beta
        self.clip_eps_low = clip_eps_low
        self.clip_eps_high = clip_eps_high if clip_eps_high else clip_eps_low
        self.delta = delta
        self.importance_sampling_level = importance_sampling_level
        self.loss_type = loss_type
        self.gen_max_new_tokens = gen_max_new_tokens

    def forward(
            self,
            log_probs: torch.Tensor,
            old_log_probs: torch.Tensor,
            ref_log_probs: torch.Tensor,
            completion_mask: torch.Tensor,
            advantages: torch.Tensor
    ) -> torch.Tensor:

        if self.beta != 0.0:
            per_token_kl = torch.exp(ref_log_probs - log_probs) - (ref_log_probs - log_probs) - 1
        else:
            per_token_kl = None

        log_ratio = log_probs - old_log_probs
        if self.importance_sampling_level == "seq":
            # GSPO
            log_importance_weights = (log_ratio * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)
            log_importance_weights = log_importance_weights.unsqueeze(-1)
        else:
            # GRPO
            log_importance_weights = log_ratio

        coef_1 = torch.exp(log_importance_weights)
        coef_2 = torch.clamp(coef_1, 1 - self.clip_eps_low, 1 + self.clip_eps_high)

        # Two-sided clipping
        if self.delta is not None:
            coef_1 = torch.clamp(coef_1, max=self.delta)

        per_token_loss1 = coef_1 * advantages
        per_token_loss2 = coef_2 * advantages
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)

        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "bnpo":
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            assert self.gen_max_new_tokens is not None
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.gen_max_new_tokens)
        else:
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()

        return loss
