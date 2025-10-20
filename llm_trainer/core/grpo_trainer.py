"""
GRPO (Group Relative Policy Optimization) Trainer 实现

GRPO 是一种基于组相对优势的强化学习训练方法，用于训练大语言模型。
该训练器继承自基础 Trainer 类，实现了以下核心功能：

1. 策略优化：通过比较同组内不同回答的相对优势来优化模型策略
2. 奖励函数：使用自定义奖励函数评估模型生成的回答质量
3. 参考模型：维护一个参考模型用于计算 KL 散度，防止策略偏移过大
4. 批量生成：支持为每个提示生成多个候选回答进行比较

主要训练流程：
1. 使用当前模型为每个提示生成多个候选回答
2. 通过奖励函数计算每个回答的奖励分数
3. 计算组内相对优势（advantages）
4. 使用 GRPO 损失函数优化模型参数
5. 定期同步参考模型参数以保持训练稳定性

"""

from typing import Tuple, List, Union, Callable, Optional
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torch.distributed as dist
import torch.nn.functional as F

# 延迟导入以避免循环导入
from .trainer import Trainer
from .train_configs import TrainConfig, TrainConfigBase, SFTTrainConfig, DPOTrainConfig, GRPOTrainConfig
from data_pipeline.sample_datasets import GRPORolloutDataset
from .loss import GRPOLoss
from ..infrastructure.tools import TrainerTools
from ..evaluation.generate_utils import batch_generate
from ..infrastructure.log import log
from ..utils.utils import autocast

from ..distributed.partition_utils import (
    sync_model_params,
    unwrap_model_for_generation
)

from ..distributed.checkpoint import (
    save_checkpoint,
    save_best_checkpoint,
    save_steps,
)

class GRPOTrainer(Trainer):
    """
    GRPO (Group Relative Policy Optimization) 训练器
    
    该训练器实现了基于组相对优势的策略优化算法，用于训练大语言模型。
    GRPO 通过比较同一提示下多个生成回答的相对质量来优化模型策略。
    
    核心特性：
    - 组内相对优势计算：为每个提示生成多个回答，计算相对优势
    - 参考模型维护：保持一个参考模型用于 KL 散度计算
    - 自定义奖励函数：支持用户定义的奖励函数评估回答质量
    - 分布式训练支持：完全支持多 GPU 分布式训练
    
    Args:
        train_config (GRPOTrainConfig): GRPO 训练配置，包含所有训练超参数
        reward_func (Callable): 奖励函数，接收 (prompts, completions, answers) 返回奖励列表
        eval_prompts (List[str]): 评估时使用的提示列表
        eval_image_tags (Optional[List[str]]): 可选的图像标签，用于多模态训练
    """
    
    def __init__(
            self,
            *,
            train_config: GRPOTrainConfig,
            reward_func: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], List[float]],
            eval_prompts: List[str],
            eval_image_tags: Optional[List[str]] = None
    ):
        # 调用父类初始化方法，设置基础训练组件
        super().__init__(
            train_config=train_config,
            eval_prompts=eval_prompts,
            eval_image_tags=eval_image_tags
        )

        # GRPO 特有的配置和组件
        self.packed_sequences = False  # GRPO 不使用序列打包，每个样本独立处理
        self.reward_func = reward_func  # 用户定义的奖励函数
        self.ref_model = self._init_ref_model()  # 初始化参考模型

        # 填充序列的实现策略
        # 默认使用 torch 提供的 pad_sequence，如果不支持 padding_side 参数则回退到反转方式
        self._use_origin_pad_sequence = True

    def _init_ref_model(self):
        """
        初始化参考模型 (Reference Model)
        
        参考模型用于计算 KL 散度，防止训练过程中策略偏移过大。
        参考模型的参数在训练开始时与主模型相同，但在训练过程中保持不变。
        
        Returns:
            torch.nn.Module or None: 参考模型实例，如果 beta=0 则返回 None
            
        Note:
            - 当 loss_beta == 0 时，不使用 KL 散度约束，因此不需要参考模型
            - 参考模型设置为评估模式且参数不需要梯度
        """
        # beta == 0，不需要 ref_model，不使用 KL 散度约束
        if self.train_config.grpo_config.loss_beta == 0.0:
            return None

        # 创建与主模型相同架构的参考模型
        ref_model = self._new_model(self.train_config)

        # 使用分布式工具处理参考模型，但不保存实例（save_instance=False）
        ref_model, _ = TrainerTools().parallel.process(
            model=ref_model,
            optimizer=None,  # 参考模型不需要优化器
            kwargs=self._init_ref_model_args(),
            save_instance=False  # 不保存到工具实例中
        )

        # 设置参考模型为评估模式，不参与训练
        ref_model.eval()
        # 冻结参考模型的所有参数，不计算梯度
        for param in ref_model.parameters():
            param.requires_grad = False

        return ref_model

    def _init_loss(self):
        """
        初始化 GRPO 损失函数
        
        创建 GRPOLoss 实例，配置所有相关的超参数。
        GRPO 损失函数结合了策略梯度损失和 KL 散度约束。
        
        Returns:
            GRPOLoss: GRPO 损失函数实例
        """
        criterion = GRPOLoss(
            beta=self.train_config.grpo_config.loss_beta,  # KL 散度约束权重
            clip_eps_low=self.train_config.grpo_config.loss_clip_eps,  # 下界裁剪阈值
            clip_eps_high=self.train_config.grpo_config.loss_clip_eps_high,  # 上界裁剪阈值
            delta=self.train_config.grpo_config.loss_delta,  # 优势函数的偏移量
            importance_sampling_level=self.train_config.grpo_config.loss_importance_sampling_level,  # 重要性采样级别
            loss_type=self.train_config.grpo_config.loss_type,  # 损失函数类型
            gen_max_new_tokens=self.train_config.grpo_config.gen_max_new_tokens  # 生成的最大新 token 数
        )

        return criterion

    def _convert_train_args(self) -> Tuple[dict, dict, dict]:
        """
        转换训练参数配置
        
        重写父类方法，为 GRPO 训练定制数据加载器配置。
        GRPO 需要特殊的 collate_fn 来处理变长序列。
        
        Returns:
            Tuple[dict, dict, dict]: 并行配置、数据加载器配置、采样器配置
        """
        # 获取父类的基础配置
        parallel_kwargs, data_loader_kwargs, sampler_kwargs = super()._convert_train_args()
        
        # 更新数据加载器配置，使用恒等函数作为 collate_fn
        # 这样可以保持原始数据结构，不进行自动批处理
        data_loader_kwargs.update({"collate_fn": lambda x: x})

        return parallel_kwargs, data_loader_kwargs, sampler_kwargs

    def _create_dataset(self, file_idx) -> Tuple[Dataset, str]:
        """
        创建 GRPO 训练数据集
        
        为指定的文件索引创建 GRPORolloutDataset 实例。
        
        Args:
            file_idx (int): 文件索引
            
        Returns:
            Tuple[Dataset, str]: 数据集实例和文件路径
        """
        file_path = self.train_config.file_dataset[file_idx]
        return GRPORolloutDataset(file_path), file_path

    def _calc_loss(self, inputs, attention_mask, logits, labels): ...

    def _left_pad_sequence(
            self,
            sequences: Union[torch.Tensor, List[torch.Tensor]],
            padding_value: float,
    ) -> torch.Tensor:
        """
        左侧填充序列到相同长度
        
        PyTorch 的 pad_sequence 默认进行右侧填充，但 GRPO 需要左侧填充。
        该方法首先尝试使用 PyTorch 的 padding_side 参数，如果不支持则使用反转策略。
        
        Args:
            sequences: 需要填充的序列列表或张量
            padding_value: 填充值
            
        Returns:
            torch.Tensor: 左侧填充后的张量 [batch_size, max_seq_len]
            
        Note:
            反转策略：先反转序列 → 右侧填充 → 再反转，实现左侧填充效果
        """
        if self._use_origin_pad_sequence:
            try:
                # 尝试使用 PyTorch 原生的左侧填充功能
                return pad_sequence(sequences, batch_first=True, padding_value=padding_value, padding_side='left')
            except:
                # 如果不支持 padding_side 参数，回退到反转策略
                self._use_origin_pad_sequence = False
                return self._left_pad_sequence(sequences, padding_value)
        else:
            # 反转每个序列的顺序（如 [1,2,3] → [3,2,1]）
            reversed_sequences = [seq.flip(dims=(0,)) for seq in sequences]
            # 使用默认的右侧填充
            padded_reversed = pad_sequence(reversed_sequences, batch_first=True, padding_value=padding_value)
            # 再次反转序列顺序，恢复原始方向（填充在左侧）
            return padded_reversed.flip(dims=(1,))

    def _selective_log_softmax(self, logits, input_ids):
        """
        计算指定 token 的对数概率
        
        从模型输出的 logits 中选择对应于 input_ids 的 token 的对数概率。
        这用于计算模型对特定 token 序列的似然度。
        
        Args:
            logits: 模型输出的 logits [batch_size, seq_len, vocab_size]
            input_ids: 目标 token IDs [batch_size, seq_len]
            
        Returns:
            torch.Tensor: 选定 token 的对数概率 [batch_size, seq_len]
        """
        # 将原始 logits 转换为词汇表维度上的对数概率
        # [batch_size, seq_len, vocab_size]
        log_probs = F.log_softmax(logits, dim=-1)

        # 将 input_ids 从 (batch_size, seq_len) 重塑为 (batch_size, seq_len, 1) 以便收集
        # 然后收集 input_ids 中每个 token 的对数概率
        selected_log_probs = log_probs.gather(dim=-1, index=input_ids.unsqueeze(-1))

        # 移除额外的最后一个维度，恢复到形状 (batch_size, seq_len)
        return selected_log_probs.squeeze(-1)

    def _compute_log_probabilities(
            self,
            model,
            input_ids,
            attention_mask,
            logits_to_keep
    ):
        """
        计算生成部分的对数概率
        
        该方法计算模型对生成部分（非提示部分）token 的对数概率。
        这是 GRPO 算法中计算策略梯度的关键步骤。
        
        Args:
            model: 语言模型
            input_ids: 完整的输入序列（提示 + 生成内容）
            attention_mask: 注意力掩码
            logits_to_keep: 需要保留的生成 token 数量
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: 对数概率和辅助损失
            
        Example:
            提示部分: [1, 2, 3]
            生成内容: [4, 5]，logits_to_keep=2
            输入序列: [1, 2, 3, 4, 5]
            模型输出: [2, 3, 4, 5, 6]（预测下一个 token）
            我们需要: [4, 5] 的概率（生成部分）
        """
        # 提示部分[1, 2, 3]
        # 生成模型生成的内容是[4, 5]，logits_to_keep=2
        # 则下面的输入 [1, 2, 3, 4, 5], 正常情况下输出是[2, 3, 4, 5, 6]
        # logits_to_keep=2，时输出[5, 6]
        # 但是我们想要的[4, 5]部分
        # 所以需要logits_to_keep=2+1，输出[4, 5, 6]

        # 前向传播获取模型输出
        # [batch_size, total_seq_len, vocab_size]
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            logits_to_keep=logits_to_keep + 1  # +1 是为了获取正确的生成部分 logits
        )

        # 移除最后一个位置的 logits（因为它预测序列外的下一个 token）
        # [batch_size, total_seq_len - 1, vocab_size]
        logits = outputs['logits'][:, :-1, :]

        # 只保留生成部分的 input_ids 和对应的 logits
        input_ids = input_ids[:, -logits_to_keep:]  # 生成部分的 token IDs
        logits = logits[:, -logits_to_keep:, :]     # 对应的 logits

        # 计算并返回选定 token 的对数概率
        return self._selective_log_softmax(logits, input_ids), outputs['aux_loss']

    @staticmethod
    def _compute_approx_kl(log_probs: torch.Tensor, old_log_probs: torch.Tensor, completion_mask: torch.Tensor) -> torch.Tensor:
        """
        计算近似 KL 散度用于早停（PPO/GRPO 常用的 k1 估计器）：
        approx_kl = E[log_pi_old - log_pi_new] = E[-log_ratio]

        说明：
        - 使用生成内容的掩码 completion_mask 只在有效 token 上取平均。
        - 当掩码无有效 token 时返回 0.0，避免 NaN。

        Args:
            log_probs: 当前策略在选定 token 上的 log π_new，形如 [B, T]
            old_log_probs: 旧策略在同一 token 上的 log π_old，形如 [B, T]
            completion_mask: 生成内容的有效掩码（0/1），形如 [B, T]

        Returns:
            torch.Tensor: 单标量张量，代表有效 token 上的近似 KL 均值
        """
        # 掩码转换为布尔型并计算有效 token 数
        mask = completion_mask.bool()
        valid_count = mask.sum()
        if valid_count.item() == 0:
            return torch.zeros((), dtype=log_probs.dtype, device=log_probs.device)

        # log_ratio = log π_new - log π_old
        log_ratio = log_probs - old_log_probs
        # 近似 KL = E[-log_ratio] = E[log π_old - log π_new]
        approx_kl = (-log_ratio[mask]).mean()
        return approx_kl

    def _compute_group_relative_advantages(self, rewards):
        """
        计算组内相对优势 (Group Relative Advantages)
        
        GRPO 的核心思想是比较同一提示下不同回答的相对质量。
        该方法将奖励标准化为相对优势，用于策略梯度计算。
        
        Args:
            rewards: 所有回答的奖励分数 [batch*group_size]
            
        Returns:
            torch.Tensor: 标准化的相对优势 [batch*group_size, 1]
            
        算法步骤：
        1. 将奖励按组重塑（每组对应一个提示的多个回答）
        2. 计算每组的均值和标准差
        3. 使用 z-score 标准化得到相对优势
        """
        group_size = self.train_config.grpo_config.group_size

        # 将奖励重塑为按提示分组的形状
        # [batch, group_size] - 每行是一个提示的多个回答的奖励
        rewards_by_group = rewards.view(-1, group_size)

        # 计算每个提示组的均值和标准差
        # [batch] - 每个提示组的统计量
        group_means = rewards_by_group.mean(dim=1)
        group_stds = rewards_by_group.std(dim=1)

        # 将均值和标准差扩展到与原始平坦奖励张量相同的形状
        # [batch*group_size] - 每个回答对应其组的统计量
        expanded_means = group_means.repeat_interleave(group_size)
        expanded_stds = group_stds.repeat_interleave(group_size)

        # 使用 z-score 标准化奖励得到优势
        # [batch*group_size] - 相对于组内均值的标准化优势
        advantages = (rewards - expanded_means) / (expanded_stds + 1e-4)  # 添加小常数防止除零

        # [batch*group_size, 1] - 添加维度用于 token 级别的操作
        return advantages.unsqueeze(1)

    def _generate_completions(self, model, prompts, group_size: int):
        """
        为每个提示生成多个候选回答
        
        GRPO 需要为每个提示生成多个不同的回答进行比较。
        该方法使用批量生成为每个提示产生 group_size 个候选回答。
        
        Args:
            model: 用于生成的语言模型
            prompts: 提示序列列表 [List[torch.Tensor]]
            group_size: 每个提示生成的候选回答数量
            
        Returns:
            Tuple: (prompt_ids, prompt_masks, completion_ids, completion_masks)
                - prompt_ids: 填充后的提示 token IDs [batch*group_size, max_prompt_len]
                - prompt_masks: 提示的注意力掩码 [batch*group_size, max_prompt_len]
                - completion_ids: 生成的回答 token IDs [batch*group_size, max_gen_len]
                - completion_masks: 生成回答的掩码 [batch*group_size, max_gen_len]
        """
        pad_token_id = TrainerTools().tokenizer.pad
        device = TrainerTools().parallel.device

        # 左侧填充，对齐提示长度到相同尺寸
        # [batch, max_prompt_len]
        prompt_ids = self._left_pad_sequence(prompts, padding_value=pad_token_id)
        prompt_ids = prompt_ids.to(device)

        prompt_len = prompt_ids.shape[1]  # 记录提示长度，用于后续分离生成内容

        # 为每个提示复制 group_size 份，准备生成多个候选回答
        # [batch*group_size, max_prompt_len]
        prompt_ids = prompt_ids.repeat_interleave(group_size, 0)
        # 创建注意力掩码，非填充位置为 True
        # [batch*group_size, max_prompt_len]
        prompt_masks = prompt_ids != pad_token_id

        # 使用批量生成函数为所有提示生成回答
        # [batch*group_size, max_prompt_len+max_gen_len]
        outputs: torch.Tensor = batch_generate(
            model=model,
            tokens=prompt_ids,  # 输入的提示 tokens
            pad_token_id=pad_token_id,
            attention_mask=prompt_masks,
            max_position_embeddings=self.train_config.model_config.max_position_embeddings,
            max_new_tokens=self.train_config.grpo_config.gen_max_new_tokens,  # 最大生成长度
            temperature=self.train_config.grpo_config.gen_temperature,  # 生成温度
            k=self.train_config.grpo_config.gen_k,  # top-k 采样
            p=self.train_config.grpo_config.gen_p,  # top-p 采样
            device=device,
            suppress_tokens=self.train_config.grpo_config.gen_suppress_tokens  # 抑制的 token
        )

        # 分离生成的回答部分（移除提示部分）
        # [batch*group_size, max_gen_len]
        completion_ids = outputs[:, prompt_len:]
        # 创建生成内容的掩码，非填充位置为 1
        # [batch*group_size, max_gen_len]
        completion_masks = (completion_ids != pad_token_id).int()

        return prompt_ids, prompt_masks, completion_ids, completion_masks

    def _generate_rollout_data(self, generate_model, batch_data: List[dict]):
        """
        生成 GRPO 训练所需的 rollout 数据
        
        该方法是 GRPO 训练的核心数据准备步骤，包括：
        1. 为每个提示生成多个候选回答
        2. 计算旧策略和参考策略的对数概率
        3. 准备训练所需的所有数据结构
        
        Args:
            generate_model: 用于生成回答的模型（通常是当前训练模型的副本）
            batch_data: 批次数据，包含提示和答案
            
        Returns:
            dict: 包含训练所需所有数据的字典
                - input_ids: 完整输入序列（提示+生成内容）
                - attention_mask: 注意力掩码
                - completion_mask: 生成内容掩码
                - old_log_probs: 旧策略的对数概率
                - ref_log_probs: 参考策略的对数概率
                - completion_ids: 生成的回答 token IDs
                - repeated_prompts/answers: 重复的提示和答案（用于奖励计算）
                - logits_to_keep: 需要保留的 logits 数量
        """
        prompts = [item["prompt"] for item in batch_data]
        answers = [item["answer"] for item in batch_data]
        group_size = self.train_config.grpo_config.group_size

        # 使用 no_grad 替换 inference_mode 避免反向传播问题
        # 修复问题：Inference tensors cannot be saved for backward. To work around you can make a clone to get a normal
        with torch.no_grad():
        # with torch.inference_mode():
            # 为每个提示生成多个候选回答
            prompt_ids, prompt_mask, completion_ids, completion_mask = self._generate_completions(generate_model, prompts, group_size)
            
            # 拼接提示和生成内容，形成完整的输入序列
            input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
            logits_to_keep = completion_ids.shape[1]  # 生成内容的长度

            # 计算当前模型（旧策略）的对数概率，用于重要性采样
            old_log_probs, _ = self._compute_log_probabilities(generate_model, input_ids, attention_mask, logits_to_keep)

            # 如果存在参考模型，计算参考策略的对数概率用于 KL 散度约束
            if self.ref_model:
                ref_log_probs, _ = self._compute_log_probabilities(self.ref_model, input_ids, attention_mask, logits_to_keep)
            else:
                ref_log_probs = None

        # 为奖励函数准备重复的提示和答案
        # 每个原始提示/答案重复 group_size 次，对应生成的多个候选回答
        repeated_prompts = [p for p in prompts for _ in range(group_size)]
        repeated_answers = [a for a in answers for _ in range(group_size)]

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'completion_mask': completion_mask,
            'old_log_probs': old_log_probs,
            'ref_log_probs': ref_log_probs,
            'completion_ids': completion_ids,
            'repeated_prompts': repeated_prompts,
            'repeated_answers': repeated_answers,
            'logits_to_keep': logits_to_keep
        }

    def _maximize_grpo_objective(self, rollout_data):
        """
        最大化 GRPO 目标函数
        
        该方法实现 GRPO 算法的核心优化步骤：
        1. 使用奖励函数评估生成的回答质量
        2. 计算组内相对优势
        3. 计算当前策略的对数概率
        4. 使用 GRPO 损失函数计算最终损失
        
        Args:
            rollout_data: 包含所有必要数据的字典（来自 _generate_rollout_data）
            
        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - loss: GRPO 损失
            - aux_loss: 额外辅助损失（如有）
            - approx_kl: 当前策略相对旧策略的近似 KL（用于目标 KL 早停）
        """
        device = TrainerTools().parallel.device

        # 从 rollout 数据中提取所有必要的组件
        input_ids = rollout_data['input_ids']
        attention_mask = rollout_data['attention_mask']
        completion_mask = rollout_data['completion_mask']
        old_log_probs = rollout_data['old_log_probs']  # 旧策略的对数概率
        ref_log_probs = rollout_data['ref_log_probs']  # 参考策略的对数概率
        logits_to_keep = rollout_data['logits_to_keep']
        completion_ids = rollout_data['completion_ids']
        repeated_prompts = rollout_data['repeated_prompts']
        repeated_answers = rollout_data['repeated_answers']

        # 使用奖励函数计算每个生成回答的奖励分数
        # [batch*group_size]
        rewards = torch.tensor(
            self.reward_func(repeated_prompts, completion_ids, repeated_answers),
            dtype=torch.float32,
            device=device
        )

        # 计算组内相对优势，这是 GRPO 算法的核心
        # [batch*group_size, 1]
        advantages = self._compute_group_relative_advantages(rewards)

        # 计算当前策略（正在训练的模型）的对数概率
        log_probs, aux_loss = self._compute_log_probabilities(self.train_model, input_ids, attention_mask, logits_to_keep)

        # 使用 GRPO 损失函数计算最终损失
        # 该损失结合了策略梯度损失和 KL 散度约束
        loss = self.criterion(
            log_probs=log_probs,          # 当前策略的对数概率
            old_log_probs=old_log_probs,  # 旧策略的对数概率（用于重要性采样）
            ref_log_probs=ref_log_probs,  # 参考策略的对数概率（用于 KL 约束）
            completion_mask=completion_mask,  # 生成内容的掩码
            advantages=advantages         # 组内相对优势
        )
        # 计算近似 KL 供目标 KL 早停使用（PPO 风格）
        approx_kl = self._compute_approx_kl(log_probs=log_probs, old_log_probs=old_log_probs, completion_mask=completion_mask)

        return loss, aux_loss, approx_kl

    def train(self):
        """
        执行 GRPO 训练的主循环
        
        该方法实现完整的 GRPO 训练流程，包括：
        1. 多轮次训练循环
        2. 参考模型参数同步
        3. 数据集处理和批次训练
        4. 生成 rollout 数据
        5. GRPO 目标函数优化
        6. 检查点保存和评估
        
        训练过程特点：
        - 支持多文件数据集训练
        - 支持分布式训练
        - 包含梯度裁剪和损失缩放
        - 定期保存检查点和最佳模型
        - 异常处理和恢复机制
        """
        # 初始化训练状态变量
        global_steps = 0  # 全局训练步数计数器
        skipping_train = False  # 是否跳过训练（用于断点恢复）

        current_loss: float = 0.0  # 当前批次的损失值
        last_best_checkpoint_loss: Optional[float] = None  # 最佳检查点的损失值

        # 辅助损失系数，用于平衡主损失和辅助损失
        aux_loss_coef = self.train_config.loss_config.aux_loss_coef

        # 开始多轮次训练循环
        for epoch in range(self.train_config.n_epochs):
            # 如果存在参考模型，在每个epoch开始同步当前模型参数到参考模型
            # 使用 mixup_alpha 控制参数混合比例
            if self.ref_model:
                sync_model_params(
                    _from=self.train_model,
                    _to=self.ref_model,
                    mixup_alpha=self.train_config.grpo_config.mixup_alpha
                )

            # 获取训练文件数量，支持多文件数据集训练
            file_count = len(self.train_config.file_dataset)

            # 遍历每个训练文件
            for file_idx in range(file_count):
                # 创建当前文件的数据集和数据加载器
                dataset, file_path = self._create_dataset(file_idx)

                train_data_loader = TrainerTools().parallel.process_dataloader(
                    dataset=dataset,
                    data_loader_kwargs=self.data_loader_kwargs,
                    sampler_kwargs=self.sampler_kwargs
                )

                # 初始化批次相关变量
                last_ckpt_batch = 0  # 上次保存检查点的批次
                batch_count_per_file = len(train_data_loader)  # 当前文件的批次总数

                # 通知分布式训练系统开始新的轮次和文件
                TrainerTools().parallel.on_epoch_start(epoch)
                self._on_file_start(epoch, file_path, file_idx, file_count)

                # 遍历当前文件的每个批次
                for batch, batch_data in enumerate(train_data_loader):
                    global_steps += 1
                    
                    # 断点恢复逻辑：跳过已训练的步数
                    if global_steps < self.last_global_steps:
                        skipping_train = True
                        continue

                    # 同步跳过训练状态（分布式训练需要）
                    if skipping_train:
                        TrainerTools().parallel.wait('skip train')
                        skipping_train = False

                    # === 生成阶段 ===
                    if TrainerTools().parallel.is_main_process:
                        log(f'start generate for batch {batch}/{batch_count_per_file}')

                    # 使用当前模型生成 rollout 数据
                    # unwrap_model_for_generation 确保模型处于生成模式
                    with unwrap_model_for_generation(self.train_model) as generate_model:
                        rollout_data = self._generate_rollout_data(generate_model, batch_data)

                    # 清理 GPU 缓存，避免内存溢出
                    torch.cuda.empty_cache()

                    # === 训练阶段 ===
                    try:
                        if TrainerTools().parallel.is_main_process:
                            log(f'start train for batch {batch}/{batch_count_per_file}')

                        # 执行多步 GRPO 优化
                        for grpo_step in range(self.train_config.grpo_config.grpo_steps):
                            # 使用自动混合精度加速训练
                            with autocast(TrainerTools().parallel.device_type):
                                # 计算 GRPO 损失和辅助损失
                                loss, aux_loss, approx_kl = self._maximize_grpo_objective(rollout_data)
                                
                                # 如果存在辅助损失，加权合并到主损失中
                                if aux_loss_coef and aux_loss:
                                    loss += aux_loss_coef * aux_loss

                            # 执行反向传播
                            self._backward_loss(loss)

                            # 分布式训练：同步损失值
                            if TrainerTools().parallel.parallel_train:
                                dist.all_reduce(loss, dist.ReduceOp.AVG)

                            # 保存当前损失值用于日志记录
                            current_loss = loss.detach().item()

                            # 注意：梯度裁剪功能已由 DeepSpeed 内部集成处理

                            # 执行优化器步骤和学习率调度
                            self._step()

                            # 记录训练日志
                            self._log_loss(
                                epoch_tag=f'epoch: {epoch}',
                                file_tag=f'file: {file_idx + 1}/{file_count}',
                                batch_tag=f'batch: {batch}/{batch_count_per_file}, grpo_step={grpo_step}',
                                loss=current_loss
                            )

                            # === 目标 KL 早停逻辑（PPO/SpinningUp 风格）===
                            target_kl = self.train_config.grpo_config.target_kl
                            if target_kl is not None:
                                # 将近似 KL 在分布式环境下做均值聚合，确保一致判定
                                if TrainerTools().parallel.parallel_train:
                                    dist.all_reduce(approx_kl, dist.ReduceOp.AVG)
                                approx_kl_val = float(approx_kl.detach().item())
                                if TrainerTools().parallel.is_main_process:
                                    log(f'approx_kl={approx_kl_val:.6f}, target_kl={target_kl:.6f}')
                                # 超过阈值则提前结束当前 batch 后续 GRPO 步
                                if approx_kl_val > target_kl:
                                    if TrainerTools().parallel.is_main_process:
                                        log(f'[early-stop] exceed target_kl at grpo_step={grpo_step}, stop further updates for this batch.')
                                    break
                    except Exception as e:
                        # 异常处理：记录错误并继续训练
                        self._on_exception(e, epoch, batch)
                    finally:
                        # 保存训练步数和学习率调度器状态
                        save_steps(global_steps=global_steps, lr_scheduler=self.lr_scheduler)

                        # 定期保存检查点和评估模型
                        if (batch - last_ckpt_batch) >= self.train_config.eval_batch_interval:
                            # 保存常规检查点
                            save_checkpoint(model=self.train_model, optimizer=self.optimizer)
                            
                            # 如果当前损失更好，保存最佳检查点
                            if save_best_checkpoint(current_loss, last_best_checkpoint_loss):
                                last_best_checkpoint_loss = current_loss

                            last_ckpt_batch = batch
                            # 执行批次结束回调（可能包含评估）
                            self._on_batch_end(tag=f'epoch:{epoch}/batch:{batch}')

                        # 清理损失变量，释放内存
                        try:
                            del loss
                        except UnboundLocalError: ...

            # === 轮次结束处理 ===
            if not skipping_train:
                # 保存轮次结束时的状态
                save_steps(global_steps=global_steps, lr_scheduler=self.lr_scheduler)

                # 保存轮次结束检查点
                save_checkpoint(model=self.train_model, optimizer=self.optimizer)
                if save_best_checkpoint(current_loss, last_best_checkpoint_loss):
                    last_best_checkpoint_loss = current_loss

                # 通知分布式训练系统轮次结束
                TrainerTools().parallel.on_epoch_end(epoch)
                # 执行轮次结束回调
                self._on_epoch_end(tag=f'epoch:{epoch}')

        # 训练完成，销毁分布式训练环境
        TrainerTools().parallel.destroy()