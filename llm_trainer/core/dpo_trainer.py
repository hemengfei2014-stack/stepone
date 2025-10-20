from typing import Tuple, List, Optional, Union
import torch
from torch.utils.data import Dataset
import torch.distributed as dist
import torch.nn.functional as F

# 延迟导入以避免循环导入
from .trainer import Trainer
from .train_configs import TrainConfig, TrainConfigBase, SFTTrainConfig, DPOTrainConfig, GRPOTrainConfig
from data_pipeline.sample_datasets import DPODataset
from .loss import DPOLoss
from ..infrastructure.tools import TrainerTools
from ..utils.utils import (
    autocast,
    get_dpo_collate_fn,
    fill_loss_mask
)
from ..utils.metrics import compute_kl_chosen_rejected
from ..distributed.partition_utils import sync_model_params

from ..distributed.checkpoint import (
    save_checkpoint,
    save_best_checkpoint,
    save_steps,
)


class DPOTrainer(Trainer):
    def __init__(
            self,
            *,
            train_config: DPOTrainConfig,
            eval_prompts: List[str],
            eval_image_tags: Optional[List[str]] = None
    ):
        super().__init__(
            train_config=train_config,
            eval_prompts=eval_prompts,
            eval_image_tags=eval_image_tags
        )
        self.packed_sequences = False
        self.ref_model = self._init_ref_model()

    def _init_ref_model(self):
        ref_model = self._new_model(self.train_config)

        ref_model, _ = TrainerTools().parallel.process(
            model=ref_model,
            optimizer=None,
            kwargs=self._init_ref_model_args(),
            save_instance=False
        )

        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad = False

        sync_model_params(
            _from=self.train_model,
            _to=ref_model
        )

        return ref_model

    def _init_loss(self):
        criterion = DPOLoss(
            beta=self.train_config.dpo_config.loss_beta,
            label_smoothing=self.train_config.dpo_config.loss_label_smoothing,
            loss_mode=getattr(self.train_config.dpo_config, 'loss_mode', 'dpo'),
            cdpo_alpha=getattr(self.train_config.dpo_config, 'cdpo_alpha', 0.0),
            rdpo_delta=getattr(self.train_config.dpo_config, 'rdpo_delta', 0.0)
        )

        return criterion

    def _convert_train_args(self) -> Tuple[dict, dict, dict]:
        dpo_collate_fn = get_dpo_collate_fn(self.train_config.mask_prompt)
        parallel_kwargs, data_loader_kwargs, sampler_kwargs = super()._convert_train_args()
        data_loader_kwargs.update({"collate_fn": dpo_collate_fn})

        return parallel_kwargs, data_loader_kwargs, sampler_kwargs

    def _create_dataset(self, file_idx) -> Tuple[Dataset, str]:
        file_path = self.train_config.file_dataset[file_idx]
        max_position_embeddings = self.train_config.model_config.max_position_embeddings
        return DPODataset(file_path, max_position_embeddings), file_path

    def _calc_loss(self, inputs, attention_mask, logits, labels):
        """
        DPO训练器不需要实现此方法，因为DPO损失的计算在train方法中直接完成。
        DPO使用特殊的对比损失计算方式，需要同时处理chosen和rejected两个序列。

        参数：
        - inputs: 输入token序列
        - attention_mask: 注意力掩码
        - logits: 模型输出logits
        - labels: 标签序列

        返回：
        - None: DPO不使用标准的交叉熵损失计算
        """
        pass

    def _log_probs_from_logits(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        从模型输出的 `logits` 中提取与 `labels` 对齐的逐 token 对数概率（log-prob）。

        输入：
        - logits: [B, T, V]，未归一化的词表打分（每个位置对词表的分数）
        - labels: [B, T]，真实标签（teacher forcing 下，下一个位置的真实 token）

        计算思路：
        - 对于 float32/float64：使用公式 log_softmax(x_i) = x_i - logsumexp(x)，
          先按 label 索引 gather 出每个位置的 x_i，再减去该位置的 logsumexp。
        - 对于其他精度：逐行（为降低峰值显存）先做 log_softmax，再 gather label 的对数概率。

        举例：
        - 某位置的 logits（词表大小 V=5）为 [2.0, 0.5, -1.0, 3.0, 0.0]，label=3，
          则该位置的 log-prob 为 log_softmax(logits)[3]。
        返回：
        - per_token_logps: [B, T]，每个 token 的 log-prob 值。
        """
        if logits.dtype in [torch.float32, torch.float64]:
            logits_labels = torch.gather(logits, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
            logsumexp_values = torch.stack(
                [torch.logsumexp(l, dim=-1) for l in logits]  # loop to reduce peak mem consumption
            )
            log_probs_labels = logits_labels - logsumexp_values  # log_softmax(x_i) = x_i - logsumexp(x)
        else:
            log_probs_labels = []
            for row_logits, row_labels in zip(logits, labels):  # loop to reduce peak mem consumption
                row_log_probs = F.log_softmax(row_logits, dim=-1)
                row_log_probs_labels = row_log_probs.gather(dim=-1, index=row_labels.unsqueeze(-1)).squeeze(-1)
                log_probs_labels.append(row_log_probs_labels)
            log_probs_labels = torch.stack(log_probs_labels)

        return log_probs_labels


    def _logprobs(self, logits, labels, attention_mask):
        """
        计算一批序列的 log-prob（对数概率）的"总和值"和"均值"。

        输入：
        - logits: [B, T, V]，模型输出（可能包含 prompt 与回答部分）
        - labels: [B, T]，与输入等长的标签（-100 表示忽略位置）
        - attention_mask: [B, T]，1 表示有效 token，0 表示 padding

        关键步骤：
        1) loss_masks = fill_loss_mask(attention_mask.clone().bool(), labels)
           - 根据会话模板，将 prompt（如 [SYSTEM]/[USER] ... [END]）对应区间置为 False，不计入损失；
        2) teacher forcing 的对齐：
           - logits = logits[:, :-1, :]，labels = labels[:, 1:]
             用 t 处的 logits 预测 t+1 的 label；首 token 没有前驱，因此丢弃最后一个 logits，右移 labels。
        3) 将 labels 中的 -100 置为 0 的占位，避免 gather 报错（后续会用 mask 把它们乘零忽略）。
        4) 通过 _log_probs_from_logits 取每个位置的 log-prob，得到 per_token_logps=[B, T-1]。
        5) 用 loss_masks 屏蔽无效位置：
           - logprobs_sums = (per_token_logps * loss_masks).sum(-1)
           - logprobs_means = logprobs_sums / loss_masks.sum(-1)

        举例：
        - 序列：[USER]你好[BOT]我好[END]（mask_prompt=True）
          仅回答部分"我好[END]"参与 log-prob 统计；若回答长度为 3（包括 [END]），
          则 sums 为这 3 个位置的 log-prob 之和，means 为平均值。

        返回：
        - logprobs_sums: [B]，每条序列的 log-prob 总和
        - logprobs_means: [B]，每条序列的 log-prob 平均值
        """
        loss_masks = attention_mask.clone().bool()
        loss_masks = fill_loss_mask(loss_masks, labels)

        logits = logits[:, :-1, :]
        labels = labels[:, 1:].clone()
        loss_masks = loss_masks[:, 1:]

        # dummy token; we'll ignore the losses on these tokens later
        labels[labels == -100] = 0

        # Gather the log probabilities for the actual labels
        per_token_logps = self._log_probs_from_logits(logits, labels)

        # Apply the mask to set log-probs of padding tokens to 0
        logprobs_sums = (per_token_logps * loss_masks).sum(-1)
        logprobs_means = (per_token_logps * loss_masks).sum(-1) / loss_masks.sum(-1)

        return logprobs_sums, logprobs_means

    # KL 计算逻辑已抽取到 llm_trainer/utils/metrics.py，简化训练代码并提升复用性。

    def _log_loss(
            self,
            epoch_tag: str,
            file_tag: str,
            batch_tag: str,
            loss: float,
            kl_chosen: Optional[float] = None,
            kl_rejected: Optional[float] = None
    ):
        """
        在主进程记录训练损失和KL散度到控制台与日志文件。

        参数：
        - epoch_tag: epoch标签
        - file_tag: 文件标签
        - batch_tag: 批次标签
        - loss: 损失值
        """
        if TrainerTools().parallel.is_main_process:
            from ..infrastructure.log import log, get_log_dir
            import os

            if kl_chosen is not None or kl_rejected is not None:
                parts = [f"{epoch_tag}", f"{file_tag}", f"{batch_tag}", f"loss: {loss}"]
                if kl_chosen is not None:
                    parts.append(f"kl_chosen: {kl_chosen:.6f}")
                if kl_rejected is not None:
                    parts.append(f"kl_rejected: {kl_rejected:.6f}")
                log_msg = ", ".join(parts)
            else:
                log_msg = f"{epoch_tag}, {file_tag}, {batch_tag}, loss: {loss}"

            # 输出到控制台
            log(log_msg)

            # 同时写入到 log.txt 文件
            try:
                log_dir = get_log_dir()
                log_file_path = os.path.join(log_dir, 'log.txt')
                log(log_msg+'\n', log_file_path)
            except Exception as e:
                # 如果写入文件失败，至少保证控制台输出正常
                print(f"Warning: Failed to write to log.txt: {e}")

    def train(self):
        # 梯度累积步数
        gradient_accumulation_steps = self.train_config.gradient_accumulation_steps
        global_steps = 0
        skipping_train = False

        loss_accumulation = 0.0
        batches_accumulated = 0
        current_loss: float = 0.0
        last_best_checkpoint_loss: Optional[float] = None

        aux_loss_coef = self.train_config.loss_config.aux_loss_coef
        nll_loss_coef = self.train_config.dpo_config.nll_loss_coef

        for epoch in range(self.train_config.n_epochs):
            self.train_model.train()
            file_count = len(self.train_config.file_dataset)

            for file_idx in range(file_count):
                dataset, file_path = self._create_dataset(file_idx)
                train_data_loader = TrainerTools().parallel.process_dataloader(
                    dataset=dataset,
                    data_loader_kwargs=self.data_loader_kwargs,
                    sampler_kwargs=self.sampler_kwargs
                )

                last_ckpt_batch = 0
                batch_count_per_file = len(train_data_loader)

                TrainerTools().parallel.on_epoch_start(epoch)
                self._on_file_start(epoch, file_path, file_idx, file_count)

                for batch, batch_data in enumerate(train_data_loader):
                    global_steps += 1
                    if global_steps < self.last_global_steps:
                        skipping_train = True
                        continue

                    # 是否需要更新梯度
                    if skipping_train:
                        need_update_grad = False
                    elif gradient_accumulation_steps > 1:
                        need_update_grad = (batch + 1) % gradient_accumulation_steps == 0 or batch == batch_count_per_file - 1
                    else:
                        need_update_grad = True

                    # 要放在need_update_grad赋值下面，解决在继续训练时未知原因的卡死现象
                    if skipping_train:
                        TrainerTools().parallel.wait('skip train')
                        skipping_train = False

                    try:
                        chosen_inputs: torch.Tensor = batch_data['chosen_inputs'].to(TrainerTools().parallel.device)
                        chosen_labels: torch.Tensor = batch_data['chosen_labels'].to(TrainerTools().parallel.device)

                        rejected_inputs: torch.Tensor = batch_data['rejected_inputs'].to(TrainerTools().parallel.device)
                        rejected_labels: torch.Tensor = batch_data['rejected_labels'].to(TrainerTools().parallel.device)

                        chosen_attention_masks: torch.Tensor = chosen_inputs != TrainerTools().tokenizer.pad
                        rejected_attention_masks: torch.Tensor = rejected_inputs != TrainerTools().tokenizer.pad

                        # 在batch维度concat
                        # [chosen, chosen, reject, reject]
                        concat_inputs = torch.concat([chosen_inputs, rejected_inputs], dim=0)
                        concat_labels = torch.concat([chosen_labels, rejected_labels], dim=0)
                        concat_attention_masks = torch.concat([chosen_attention_masks, rejected_attention_masks], dim=0)

                        if TrainerTools().parallel.parallel_train:
                            self.train_model.require_backward_grad_sync = need_update_grad

                        with autocast(TrainerTools().parallel.device_type):
                            policy_outputs = self.train_model(concat_inputs, attention_mask=concat_attention_masks)
                            # 解释：对拼接后的 batch（chosen + rejected）计算每条序列的 log-prob
                            # - 返回值包含：logprobs_sums（总和）与 logprobs_means（均值）
                            # - sums 用于 DPO 损失（与 ref_model 对比）；means 可作为 NLL 项辅助优化
                            # 举例：若 chosen/rejected 各有 8 条，则拼后为 16 条；
                            #       前 8 条对应 chosen，后 8 条对应 rejected。
                            policy_logprobs_sums, policy_logprobs_means = self._logprobs(policy_outputs['logits'], concat_labels, concat_attention_masks)
                            aux_loss = policy_outputs.get('aux_loss')

                            with torch.no_grad():
                                ref_outputs = self.ref_model(concat_inputs, attention_mask=concat_attention_masks)
                                ref_logprobs_sums, _ = self._logprobs(ref_outputs['logits'], concat_labels, concat_attention_masks)

                            policy_chosen_logps = policy_logprobs_sums[:chosen_inputs.shape[0]]
                            policy_rejected_logps = policy_logprobs_sums[chosen_inputs.shape[0]:]

                            ref_chosen_logps = ref_logprobs_sums[:chosen_inputs.shape[0]]
                            ref_rejected_logps = ref_logprobs_sums[chosen_inputs.shape[0]:]

                            nll_loss = -policy_logprobs_means[:chosen_inputs.shape[0]].mean()

                            # calc loss
                            loss = self.criterion(
                                policy_chosen_logps,
                                policy_rejected_logps,
                                ref_chosen_logps,
                                ref_rejected_logps
                            )

                            if aux_loss_coef and aux_loss:
                                loss += aux_loss_coef * aux_loss

                            if nll_loss_coef and nll_loss:
                                loss += nll_loss_coef * nll_loss

                        if gradient_accumulation_steps > 1:
                            loss = loss / gradient_accumulation_steps

                        loss_accumulation += loss.detach().item()
                        self._backward_loss(loss)
                        batches_accumulated += 1

                        if need_update_grad:
                            loss_tensor = torch.tensor(loss_accumulation * gradient_accumulation_steps / batches_accumulated, device=TrainerTools().parallel.device)

                            if TrainerTools().parallel.parallel_train:
                                dist.all_reduce(loss_tensor, dist.ReduceOp.AVG)

                            current_loss = loss_tensor.item()

                            # DeepSpeed 已经集成了梯度裁剪功能，无需手动处理
                            self._step()

                            # 计算 KL 散度监控（chosen/rejected），使用工具函数避免重复代码
                            with torch.no_grad():
                                bs_chosen = chosen_inputs.shape[0]
                                kl_chosen, kl_rejected = compute_kl_chosen_rejected(
                                    policy_logits=policy_outputs['logits'],
                                    ref_logits=ref_outputs['logits'],
                                    labels=concat_labels,
                                    attention_mask=concat_attention_masks,
                                    bs_chosen=bs_chosen,
                                )

                            self._log_loss(
                                epoch_tag=f'epoch: {epoch}',
                                file_tag=f'file: {file_idx + 1}/{file_count}',
                                batch_tag=f'batch: {batch}/{batch_count_per_file}',
                                loss=current_loss,
                                kl_chosen=kl_chosen,
                                kl_rejected=kl_rejected
                            )
                            # reset to default
                            loss_accumulation = 0.0
                            batches_accumulated = 0
                    except Exception as e:
                        self._on_exception(e, epoch, batch)
                    finally:
                        if need_update_grad:
                            save_steps(global_steps=global_steps, lr_scheduler=self.lr_scheduler)

                            if (batch - last_ckpt_batch) >= self.train_config.eval_batch_interval:
                                save_checkpoint(model=self.train_model, optimizer=self.optimizer)
                                if save_best_checkpoint(current_loss, last_best_checkpoint_loss):
                                    last_best_checkpoint_loss = current_loss

                                last_ckpt_batch = batch
                                self._on_batch_end(tag=f'epoch:{epoch}/batch:{batch}')

                        try:
                            del loss
                        except UnboundLocalError: ...

            # end epoch
            if not skipping_train:
                save_steps(global_steps=global_steps, lr_scheduler=self.lr_scheduler)

                save_checkpoint(model=self.train_model, optimizer=self.optimizer)
                if save_best_checkpoint(current_loss, last_best_checkpoint_loss):
                    last_best_checkpoint_loss = current_loss

                TrainerTools().parallel.on_epoch_end(epoch)
                self._on_epoch_end(tag=f'epoch:{epoch}')

        TrainerTools().parallel.destroy()

