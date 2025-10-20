from typing import Optional, Tuple, List, Dict, Any, Union
import copy
import os

import torch
import torch.distributed as dist
from torch.utils.data import Dataset
from llm_model import LlmModel, VlmModel

# 延迟导入以避免循环导入
from ..infrastructure.tools import TrainerTools
from .loss import LMLoss
from data_pipeline.sample_datasets import TextDataset
from ..evaluation.eval import submit_gen_task
from ..distributed.partition_utils import unwrap_model_for_generation

from .train_configs import (
    TrainConfig,
    TrainConfigBase,
    VLMConfig,
    DsZero2Config,
    DsZero3Config
)

from ..optimization.scheduler_factory import (
    LRScheduler,
    create_lr_scheduler,
)

from ..distributed.checkpoint import (
    load_checkpoint,
    save_checkpoint,
    save_best_checkpoint,
    load_steps,
    save_steps,
)

from ..utils.utils import (
    set_seed,
    autocast,
    create_doc_boundary_mask,
    generate_position_ids,
    pretrain_collate_fn,
    get_trainable_params,
    log_model_parameter_summary,
)

from ..infrastructure.train_args_converter import TrainArgsConverter

from ..infrastructure.log import (
    log,
    get_log_dir
)

class Trainer:
    """
    训练主控制器。
    - 职责：
      - 初始化并封装模型、优化器、并行/分布式训练后端（DeepSpeed）。
      - 构建 DataLoader/Sampler 参数。
      - 管理学习率调度器与损失函数（含可选 KD）。
      - 执行前向、反向与优化步骤，记录训练/评测日志。
    - 关键概念：
      - micro-batch（train_micro_batch_size_per_gpu）：单张 GPU 上一次前/反向的 batch 大小。
      - gradient_accumulation_steps（梯度累积步数）：累计若干次 micro-batch 的梯度后再做一次优化器 step。
      - effective global batch size（有效全局 batch）：micro-batch × 梯度累积步数 × GPU 数。
        例如：batch_size=8，gradient_accumulation_steps=4，GPU 数=8，则有效全局 batch=8×4×8=256。
    """
    def __init__(
            self,
            *,
            train_config: TrainConfigBase,
            eval_prompts: List[str],
            eval_image_tags: Optional[List[str]] = None
    ):
        """
        初始化训练器。
        - 参数：
          - train_config: 训练配置（数据、优化器、DeepSpeed 等）。
          - eval_prompts: 在线评测用的提示词列表。
          - eval_image_tags: 可选，VLM 评测时的图片标签路径列表，需与 eval_prompts 等长。
        - 行为：
          - 设定随机种子，构建并行参数与 DataLoader 参数。
          - 根据并行后端决定是否启用原生 AMP（在 DeepSpeed 下会强制关闭以避免冲突）。
        """
        # 固定随机种子，确保可复现（影响 DataLoader 打乱、初始化权重、dropout 等）
        set_seed()

        # 是否打包序列，仅 pretrain 阶段需要打包序列；示例见下方注释矩阵
        # [[1, 1, eos, 2, 2, eos]]
        #   doc_boundary_mask=[[[[0., 0., 0., 0., 0., 0.],
        #           [0., 0., 0., 0., 0., 0.],
        #           [0., 0., 0., 0., 0., 0.],
        #           [-inf, -inf, -inf, 0., 0., 0.],
        #           [-inf, -inf, -inf, 0., 0., 0.],
        #           [-inf, -inf, -inf, 0., 0., 0.]]]]
        #   position_ids=[[0, 1, 2, 0, 1, 2]]
        self.packed_sequences = True

        self.train_config: TrainConfigBase = train_config
        self.eval_prompts = eval_prompts
        self.eval_image_tags = eval_image_tags
        self.eval_idx = -1
        self.last_global_steps = 0

        if self.eval_image_tags:
            assert len(self.eval_prompts) == len(self.eval_image_tags)

        # 验证并行类型必须是 DeepSpeed
        if TrainerTools().parallel.__class__.__name__ != 'DsParallel':
            raise RuntimeError("此项目仅支持 DeepSpeed 并行训练。请确保环境变量 PARALLEL_TYPE='ds'")

        # 将 TrainConfig 转换成并行后端与 DataLoader 所需的参数（DeepSpeed 配置）
        self.parallel_kwargs, self.data_loader_kwargs, self.sampler_kwargs = self._convert_train_args()

        # 注意：学习率要根据 GPU 的数量进行倍增（effective global batch 增大时通常需线性放大 LR）
        initial_lr = train_config.optim_config.initial_lr

        # 初始化模型与优化器（模型会被DeepSpeed封装为DeepSpeedEngine）
        self.train_model, self.optimizer = self._init_train_model_and_optim(initial_lr)
        # 初始化学习率调度器
        self.lr_scheduler = self._init_lr_scheduler(initial_lr)

        # 初始化损失函数（含可选 KD）
        self.criterion = self._init_loss()

        # 如果存在检查点则恢复训练状态（模型/优化器/调度器/全局步数）
        load_checkpoint(
            self.train_model,
            optimizer=self.optimizer,
            device=TrainerTools().parallel.device
        )

        steps_dict = load_steps()
        if steps_dict:
            self.last_global_steps = steps_dict['global_steps']
            if not self.last_global_steps:
                self.last_global_steps = 0

            self.lr_scheduler.restore_ckpt_dict(steps_dict)

            log(f'restore steps_dict = {steps_dict}')

        # 训练开始时打印详细配置摘要（主进程），与历史日志风格保持一致
        try:
            if TrainerTools().parallel.is_main_process:
                gas = max(1, int(self.train_config.gradient_accumulation_steps))
                micro_bs = int(self.train_config.batch_size)
                world_size = TrainerTools().parallel.world_size
                eff_global_bs = micro_bs * gas * world_size
                zero_stage = getattr(self.train_config.ds_config.zero_config, 'stage', None)
                precision = 'bf16' if (getattr(self.train_config.ds_config.bf16_config, 'enabled', False)) else (
                    'fp16' if (getattr(self.train_config.ds_config.fp16_config, 'enabled', False)) else 'fp32'
                )
                optim_name = str(self.train_config.optim_config.optim_type)

                log(
                    f"DeepSpeed Summary: zero_stage={zero_stage}, micro_batch={micro_bs}, "
                    f"gradient_accumulation_steps={gas}, world_size={world_size}, "
                    f"effective_global_batch={eff_global_bs}"
                )
                log(f"Precision: {precision}")
                log(f"Optimizer: {optim_name}, initial_lr={initial_lr}, weight_decay={self.train_config.optim_config.weight_decay}")
        except Exception:
            # 日志异常不影响训练流程
            pass

        if isinstance(train_config.model_config, VLMConfig):
            self.pixel_values_provider = train_config.pixel_values_provider
            self.tokens_per_image = train_config.model_config.tokens_per_image
        else:
            self.pixel_values_provider = None
            self.tokens_per_image = -1

    def _new_model(self, train_config: TrainConfigBase):
        """根据模型配置创建模型实例。
        - 若为多模态配置（VLMConfig）则构建 VlmModel，否则构建 LlmModel。
        """
        if isinstance(train_config.model_config, VLMConfig):
            return VlmModel(train_config.model_config)
        else:
            return LlmModel(train_config.model_config)


    def _init_train_model_and_optim(self, initial_lr: float):
        """初始化模型、并交由并行后端封装；同时构建优化器。
        返回 (wrapped_model, optimizer)。
        """
        model = self._new_model(self.train_config)

        # 若设置了 init_state_dict，按需加载（strict=False 允许部分权重不对齐）
        if self.train_config.init_state_dict:
            model.load_state_dict(self.train_config.init_state_dict, strict=False)
            self.train_config.init_state_dict = None

        # 对于 VLM 训练，若冻结 LLM 主干，则仅允许多模态投影等模块参与训练
        if self.train_config.freeze_llm_model:
            for name, param in model.named_parameters():
                # 仅让 multi_modal_projector 相关参数参与训练，其余 require_grad=False
                if not any(sub_module in name for sub_module in ['multi_modal_projector']):
                    param.requires_grad = False

            # 可选：同时将被冻结的子模块置于 eval()，避免无意义的 dropout 与 BN 统计更新
            # model.embed_tokens.eval()
            # model.layers.eval()
            # model.head_norm.eval()
            # model.lm_head.eval()

        # 主进程打印参数规模，便于评估显存需求与分布式策略
        if TrainerTools().parallel.is_main_process:
            log_model_parameter_summary(model)

        # 交由DeepSpeed封装，同时构建优化器
        model, optim = TrainerTools().parallel.process(
            model=model,
            optimizer=self._get_optim(model, initial_lr),
            kwargs=self.parallel_kwargs
        )

        return model, optim

    def _get_optim(self, model, initial_lr):
        """构建优化器（简化版）。
        由优化器工厂统一处理 DeepSpeed 判定、占位符与回退逻辑。
        """
        from ..optimization.optimizer_factory import OptimizerFactory

        return OptimizerFactory.create_optimizer_for_trainer(
            model=model,
            optim_config=self.train_config.optim_config,
            freeze_llm_model=self.train_config.freeze_llm_model,
            parallel_backend=TrainerTools().parallel,
            parallel_kwargs=self.parallel_kwargs,
            learning_rate=initial_lr,
        )

    def _init_lr_scheduler(self, initial_lr: float) -> LRScheduler:
        """根据配置使用工厂创建学习率调度器。
        - 当未启用或类型为 'none' 时，返回常数调度器；否则按类型创建。
        - 约定：本调度器在每次真正的优化器 step 之前/之后均可调用（内部保证等价），本工程选择在 step 之前调用。
        """
        return create_lr_scheduler(
            optimizer=self.optimizer,
            initial_lr=initial_lr,
            optim_config=self.train_config.optim_config,
            need_log=TrainerTools().parallel.is_main_process
        )

    def _init_loss(self):
        """构造训练用损失函数。
        - LMLoss: 语言建模交叉熵，支持对“关键 token”额外加权。
        返回：criterion。
        """
        # 可选的“关键 token”机制：对这些 token 的损失加权，强化学习重点
        critical_tokens: Optional[List[int]] = None
        critical_alpha: float = 1.0
        if self.train_config.loss_config.critical_tokens:
            critical_tokens = self.train_config.loss_config.critical_tokens
            critical_alpha = self.train_config.loss_config.critical_alpha

        criterion = LMLoss(
            critical_tokens=critical_tokens,
            critical_alpha=critical_alpha,
            vocab_size=TrainerTools().tokenizer.vocab_size
        )

        return criterion

    def _convert_train_args(self) -> Tuple[dict, dict, dict]:
        """
        将 TrainConfig 转换为：
        - parallel_kwargs: 并行/分布式后端（尤其是 DeepSpeed）所需的关键字参数。
        - data_loader_kwargs: 传给 DataLoader 的参数（batch、workers、shuffle 等）。
        - sampler_kwargs: 采样器参数（是否打乱、是否丢弃最后一个不完整 batch）。
        """
        return TrainArgsConverter.convert_train_args(self.train_config)

    def _init_ref_model_args(self) -> dict:
        """基于训练时的 parallel_kwargs 构建"推理参考模型（ref_model）"的并行参数。
        - 用途：在 DPO/GRPO 等对比式训练中，ref_model 仅用于前向评分，不需要完整的 ZeRO/激活检查点。
        - 策略：
          - 关闭 activation_checkpointing 与 gradient_clipping，减少前向开销。
          - 强制设置 zero_optimization.stage=0，避免在推理阶段出现通信阻塞。
        """
        # 验证必须是 DeepSpeed
        if TrainerTools().parallel.__class__.__name__ != 'DsParallel':
            raise RuntimeError("此项目仅支持 DeepSpeed 并行训练")

        parallel_kwargs = copy.deepcopy(self.parallel_kwargs) if self.parallel_kwargs else None

        if parallel_kwargs:
            # Reference: HF TRL 的 prepare_deepspeed 逻辑片段（此处省略 hidden_size 动态配置以避免潜在问题）
            # 生成（evaluation）时无需 activation checkpointing 与 gradient clipping
            parallel_kwargs.pop('activation_checkpointing', None)
            parallel_kwargs.pop('gradient_clipping', None)

            # ref_model 暂时先使用 stage 0，解决训练期间推理卡住/阻塞问题
            parallel_kwargs["zero_optimization"] = {"stage": 0}
            # 如果需要，可以在后续根据显存情况开放 stage 2/3 并配合 bucket_size 调优

        return parallel_kwargs

    def _create_dataset(self, file_idx) -> Tuple[Dataset, str]:
        """基于文件索引构建数据集。
        返回 (dataset, file_path)。
        - 这里将 max_position_embeddings 同时作为“最大序列长度”和“预训练打包窗口”的上限。
        """
        file_path = self.train_config.file_dataset[file_idx]
        max_position_embeddings = self.train_config.model_config.max_position_embeddings
        # TextDataset 负责将文本编码为 token 序列，并在需要时执行打包（packing）。
        return TextDataset(file_path, max_position_embeddings, max_position_embeddings), file_path

    def _calc_loss(self, inputs, attention_mask, logits, labels):
        """计算训练损失。
        - inputs: LongTensor[B, T]，输入 token id。
        - attention_mask: BoolTensor[B, T]，padding 位置为 False。
        - logits: FloatTensor[B, T, V]，模型输出的未归一化 logits。
        - labels: LongTensor[B, T]，通常为 inputs 的右移一位（或借助 collate 函数构造）。
        - 返回：标量 loss。
        """
        # 计算标准语言建模损失（交叉熵），labels 为移位后的目标 token
        loss = self.criterion(logits, labels)

        return loss

    def _backward_loss(self, loss):
        """执行反向传播。
        - DeepSpeed：委托给 engine.backward(loss)。
        """
        # 验证必须是 DeepSpeed
        if TrainerTools().parallel.__class__.__name__ != 'DsParallel':
            raise RuntimeError("此项目仅支持 DeepSpeed 并行训练")

        # DeepSpeed 管理反向传播
        self.train_model.backward(loss)

    def _step(self):
        """执行一次优化器 step 与学习率调度。
        - 在 DeepSpeed 场景：engine.step() 内部完成梯度同步、裁剪与优化器 step。
        """
        # 验证必须是 DeepSpeed
        if TrainerTools().parallel.__class__.__name__ != 'DsParallel':
            raise RuntimeError("此项目仅支持 DeepSpeed 并行训练")

        # 每个优化 step 前更新学习率（若使用调度器）
        self.lr_scheduler.step()

        # DeepSpeed 内部会在 step() 时完成梯度同步、裁剪与优化器 step，以及必要的 zero grad
        self.train_model.step()

        # 同步多进程，确保状态一致
        TrainerTools().parallel.synchronize()

    def _get_eval_data(self) -> Tuple[str, Optional[str]]:
        """获取一条评测用输入（prompt）及可选的图像标签。
        - 支持轮换式取样：每次调用返回列表中的下一条数据。
        - 若未配置评测提示，返回空字符串与 None。
        """
        # 若未配置评测提示，则返回空
        if len(self.eval_prompts) == 0:
            return '', None

        # 轮换式取样：每次取下一个 prompt / image_tag
        self.eval_idx += 1
        if self.eval_idx == len(self.eval_prompts):
            self.eval_idx = 0

        if not self.eval_image_tags:
            return self.eval_prompts[self.eval_idx], None

        return self.eval_prompts[self.eval_idx], self.eval_image_tags[self.eval_idx]

    def _log_loss(
            self,
            epoch_tag: str,
            file_tag: str,
            batch_tag: str,
            loss
    ):
        """在主进程记录训练损失到控制台与日志文件。"""
        if TrainerTools().parallel.is_main_process:
            log_dir = get_log_dir()
            log_msg = f"{epoch_tag}, {file_tag}, {batch_tag}, loss: {loss}"

            # 输出到控制台
            log(log_msg)

            # 同时写入到 log.txt 文件
            try:
                log_file_path = os.path.join(log_dir, 'log.txt')
                log(log_msg+'\n', log_file_path)
            except Exception as e:
                # 如果写入文件失败，至少保证控制台输出正常
                print(f"Warning: Failed to write to log.txt: {e}")

    def _on_exception(
            self,
            e: Exception,
            epoch: int,
            batch: int
    ):
        """捕获异常并记录到日志文件后重新抛出。
        - 记录信息包含：epoch、batch、异常类型与报错的文件/行号。
        """
        log_dir = get_log_dir()
        exception_file = e.__traceback__.tb_frame.f_globals["__file__"]
        exception_line = e.__traceback__.tb_lineno
        log_msg = f"epoch: {epoch}, batch: {batch}, {e} at {exception_file} line {exception_line}\n"
        log(log_msg, f'{log_dir}exception.txt')

        raise e

    def _get_model_dtype(self):
        """返回用于构造部分张量（如 doc_boundary_mask）的 dtype。
        - DeepSpeed 场景：返回 engine.get_data_types()[0] 对应的数据类型（通常为参数 dtype）。
        """
        # 验证必须是 DeepSpeed
        if TrainerTools().parallel.__class__.__name__ != 'DsParallel':
            raise RuntimeError("此项目仅支持 DeepSpeed 并行训练")

        import deepspeed
        assert isinstance(self.train_model, deepspeed.DeepSpeedEngine)
        return self.train_model.get_data_types()[0]

    def _eval(self, tag: str):
        """触发一次在线评测。
        - 仅在主进程进行生成（避免多进程重复输出）。
        - 根据是否是 VLM，在需要时提供 pixel_values。
        - 评测任务通过 submit_gen_task 异步提交，随后阻塞等待完成。
        """
        # 将模型从并行封装体中解包出来进行推理（只在主进程执行生成）
        with unwrap_model_for_generation(self.train_model) as generate_model:
            if TrainerTools().parallel.is_main_process:
                generate_model.eval()
                eval_prompt, eval_image_tag = self._get_eval_data()

                # VLM 任务需要像素输入；仅在配置了 pixel_values_provider 且 tag 存在时提供
                if isinstance(self.train_config.model_config, VLMConfig) and self.pixel_values_provider and eval_image_tag:
                    eval_pixel_values = self.pixel_values_provider([eval_image_tag])
                else:
                    eval_pixel_values = None

                submit_gen_task(
                    generate_model,
                    self.train_config.eval_config,
                    tag=tag,
                    prompt=eval_prompt,
                    pixel_values=eval_pixel_values,
                    max_position_embeddings=self.train_config.model_config.max_position_embeddings,
                    tokens_per_image=self.tokens_per_image
                )
                generate_model.train()

        # 等待异步生成任务完成
        TrainerTools().parallel.wait('eval')

    def _on_batch_end(self, tag: str):
        """每若干个 batch 触发一次在线评测（由训练循环根据间隔决定调用时机）。"""
        # 每若干个 batch 触发一次在线评测
        self._eval(f'sign:batch/{tag}')

    def _on_epoch_end(self, tag: str):
        """每个 epoch 结束触发一次在线评测。"""
        # 每个 epoch 结束触发一次在线评测
        self._eval(f'sign:epoch/{tag}')

    def _on_file_start(
            self,
            epoch: int,
            file_name: str,
            file_idx: int,
            file_count: int,
    ):
        """每个 epoch 处理新文件前的日志记录。"""
        if TrainerTools().parallel.is_main_process:
            log(f"epoch: {epoch}, start train {file_name}")
            log(f"train file:{file_name}, file_id:{file_idx}, file_count:{file_count}")
            log_dir = get_log_dir()
            try:
                log_file_path = os.path.join(log_dir, 'log.txt')
                log(f"epoch: {epoch}, start train {file_name}\n", log_file_path)
            except Exception as e:
                print(f"Warning: Failed to write start-train log to log.txt: {e}")


    def train(self):
        """启动训练主循环。
        - 支持断点续训：自动跳过已完成的全局步数，并等待前序任务完成。
        - 梯度累积：按 TrainConfig.gradient_accumulation_steps 聚合多个 micro-batch 的梯度再更新。
        - 在线评测：按批次间隔与 epoch 末尾触发 eval 任务并等待完成。
        - 检查点：按间隔保存 checkpoint，并维护基于最低 loss 的 best checkpoint。
        """
        # 梯度累积步数（global batch = micro-batch × GAS × GPU 数）
        gradient_accumulation_steps = self.train_config.gradient_accumulation_steps
        global_steps = 0
        skipping_train = False  # 若恢复训练，则跳过之前已训练过的步数

        loss_accumulation = 0.0  # 累积的（已除以 GAS 的）loss 之和
        batches_accumulated = 0  # 已累积的 micro-batch 数
        current_loss: float = 0.0  # 规范化后的 loss（用于日志/保存 best ckpt）
        last_best_checkpoint_loss: Optional[float] = None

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

                last_ckpt_batch = 0  # 最近一次保存 checkpoint 的 batch id
                batch_count_per_file = len(train_data_loader)

                TrainerTools().parallel.on_epoch_start(epoch)
                self._on_file_start(epoch, file_path, file_idx, file_count)

                for batch, batch_data in enumerate(train_data_loader):
                    global_steps += 1
                    # 若需要从 checkpoint 处继续训练，则先跳过历史步数对应的 batch
                    if global_steps < self.last_global_steps:
                        skipping_train = True
                        continue

                    # 计算当前 micro-batch 是否需要触发优化器 step（即达到 GAS 或处于文件末尾）
                    if skipping_train:
                        need_update_grad = False
                    elif gradient_accumulation_steps > 1:
                        # 满足累积步数 或 已到达文件最后一个 batch（尾端对齐）
                        need_update_grad = (batch + 1) % gradient_accumulation_steps == 0 or batch == batch_count_per_file - 1
                    else:
                        need_update_grad = True

                    # 等待之前等待的训练步完成，避免在继续训练时出现未知阻塞
                    if skipping_train:
                        TrainerTools().parallel.wait('skip train')
                        skipping_train = False

                    # DataLoader 输出约定：包含输入 token（inputs）与监督标签（labels），以及可选图像标识（image_tags）
                    inputs = batch_data['inputs']
                    labels = batch_data['labels']

                    try:
                        # 将输入/标签放置到目标设备
                        inputs, labels = inputs.to(TrainerTools().parallel.device), labels.to(TrainerTools().parallel.device)
                        # attention_mask: True=非 pad；用于掩蔽掉 padding 位置的注意力与损失
                        attention_mask = inputs != TrainerTools().tokenizer.pad

                        # 预训练场景下的 packed 序列：构造跨文档屏蔽的注意力 mask 与 position_ids
                        if self.packed_sequences:
                            # doc_boundary_mask: FloatTensor[1, 1, T, T]，跨文档位置填充 -inf 用于 attention mask 加成
                            doc_boundary_mask = create_doc_boundary_mask(inputs, self._get_model_dtype())
                            # position_ids: LongTensor[B, T]，同一 batch 内按每段文档从 0 重新计数
                            position_ids = generate_position_ids(inputs)
                            
                            # 记录模型dtype信息（仅在第一次执行时）
                            if not hasattr(self, '_dtype_logged'):
                                model_dtype = self._get_model_dtype()
                                if TrainerTools().parallel.is_main_process:
                                    log(f"Model dtype: {model_dtype}")
                                self._dtype_logged = True
                        else:
                            doc_boundary_mask = None
                            position_ids = None

                        # VLM：按需提供像素输入（延迟加载，避免无图像场景浪费开销）
                        if self.pixel_values_provider and 'image_tags' in batch_data:
                            image_tags = batch_data['image_tags']
                            # pixel_values: FloatTensor[B_img, C, H, W]，其 batch 维与文本 batch 对齐或内部做广播
                            pixel_values = self.pixel_values_provider(image_tags).to(TrainerTools().parallel.device)
                        else:
                            pixel_values = None

                        # DeepSpeed 自动处理梯度同步，无需手动控制
                        # autocast：根据设备类型自动选择混合精度（CUDA 上为 torch.cuda.amp.autocast）
                        with autocast(TrainerTools().parallel.device_type):
                            result = self.train_model(
                                inputs,
                                attention_mask=attention_mask,
                                doc_boundary_mask=doc_boundary_mask,
                                position_ids=position_ids,
                                pixel_values=pixel_values
                            )

                            # 计算主损失（可叠加辅助损失）
                            loss = self._calc_loss(inputs, attention_mask, result['logits'], labels)
                            if result['aux_loss'] and self.train_config.loss_config.aux_loss_coef:
                                loss += self.train_config.loss_config.aux_loss_coef * result['aux_loss']

                        # 对 loss 做梯度累积平均，避免放大梯度
                        if gradient_accumulation_steps > 1:
                            loss = loss / gradient_accumulation_steps

                        # 记录用于日志/模型选择的 loss（注意：此处取 detach().item()，不保留计算图）
                        loss_accumulation += loss.detach().item()
                        self._backward_loss(loss)
                        batches_accumulated += 1

                        if need_update_grad:
                            # 还原为规范化的 loss（乘回 GAS 并除以累积的 micro-batch 数）
                            loss_tensor = torch.tensor(loss_accumulation * gradient_accumulation_steps / batches_accumulated, device=TrainerTools().parallel.device)

                            # 多卡平均显示
                            if TrainerTools().parallel.parallel_train:
                                dist.all_reduce(loss_tensor, dist.ReduceOp.AVG)

                            current_loss = loss_tensor.item()

                            # 注意：grad clipping 由 DeepSpeed 内部集成处理，无需手动执行

                            # 执行优化器 step + lr 调度 + zero_grad
                            self._step()

                            # 训练日志
                            self._log_loss(
                                epoch_tag=f'epoch: {epoch}',
                                file_tag=f'file: {file_idx + 1}/{file_count}',
                                batch_tag=f'batch: {batch}/{batch_count_per_file}',
                                loss=current_loss
                            )
                            # 重置累积器
                            loss_accumulation = 0.0
                            batches_accumulated = 0
                    except Exception as e:
                        # 捕获任何在前向/反向阶段的异常（如显存不足、数据错误），记录并抛出
                        self._on_exception(e, epoch, batch)
                    finally:
                        if need_update_grad:
                            # 保存进度与学习率调度器状态，便于断点续训
                            save_steps(global_steps=global_steps, lr_scheduler=self.lr_scheduler)

                            # 周期性保存 checkpoint，并尝试更新 best（简单基于最低 loss）
                            if (batch - last_ckpt_batch) >= self.train_config.eval_batch_interval:
                                save_checkpoint(model=self.train_model, optimizer=self.optimizer)
                                if save_best_checkpoint(current_loss, last_best_checkpoint_loss):
                                    last_best_checkpoint_loss = current_loss

                                last_ckpt_batch = batch
                                self._on_batch_end(tag=f'epoch:{epoch}/batch:{batch}')

                        # 显式释放临时变量，避免显存/内存泄漏
                        try:
                            del loss
                        except UnboundLocalError: ...

            # end epoch
            if not skipping_train:
                # 收尾保存一次 steps 和 checkpoint，确保 epoch 末尾状态可恢复
                save_steps(global_steps=global_steps, lr_scheduler=self.lr_scheduler)

                save_checkpoint(model=self.train_model, optimizer=self.optimizer)
                if save_best_checkpoint(current_loss, last_best_checkpoint_loss):
                    last_best_checkpoint_loss = current_loss

                TrainerTools().parallel.on_epoch_end(epoch)
                self._on_epoch_end(tag=f'epoch:{epoch}')

        # 训练结束，释放分布式资源
        TrainerTools().parallel.destroy()
