from typing import Optional, Union, Callable, List, Mapping, Any
from dataclasses import dataclass, field

import torch
from llm_model import ModelConfig, VLMConfig
from data_pipeline.file_sources import FileDataset


@dataclass(kw_only=True)
class DsOffloadConfig:
    """
    DeepSpeed 参数/优化器卸载配置。
    - device: 卸载目标设备，常见为 'cpu'（也可为 'nvme'，需额外配置）。
    - pin_memory: 是否对卸载到 CPU 的张量启用 pinned memory，以提升主机与设备之间的数据传输效率。
    """
    device: str = 'cpu'
    pin_memory: bool = True


@dataclass(kw_only=True)
class DsActivationCheckpointingConfig:
    """
    激活检查点（Activation Checkpointing）配置。
    - partition_activations: 是否在层间分区保存激活，降低峰值显存。
    - cpu_checkpointing: 是否将中间激活保存到 CPU 内存（进一步节省显存，代价是 CPU/GPU 交换开销）。
    - contiguous_memory_optimization: 是否启用连续内存优化，减少碎片化。
    - number_checkpoints: 指定检查点数量；None 则由策略自动决定。
    - synchronize_checkpoint_boundary: 是否在检查点边界进行同步，便于调试/分析。
    - profile: 是否对检查点做性能分析。
    """
    partition_activations: bool = True
    cpu_checkpointing: bool = False
    contiguous_memory_optimization: bool = True
    number_checkpoints: Optional[int] = None
    synchronize_checkpoint_boundary: bool = False
    profile: bool = False


@dataclass(kw_only=True)
class DsZeROConfig:
    """
    DeepSpeed ZeRO 基础配置（Stage 0/1/2/3 通用字段）。
    - stage: ZeRO 阶段（0/1/2/3，越高越省显存，通信/管理开销可能越大）。
    - allgather_partitions / overlap_comm / reduce_scatter: 通信相关优化开关。
    - allgather_bucket_size / reduce_bucket_size: AllGather/Reduce 的 Bucket 大小（单位近似为字节，5e8≈500MB）。
    - contiguous_gradients: 是否将梯度连续化，降低碎片化与 AllReduce/RS 次数。
    注意：reduce_bucket_size/allgather_bucket_size 可设为数值或 'auto'（视具体实现）。
    """
    stage: int
    allgather_partitions: Optional[bool] = True
    allgather_bucket_size: Optional[int] = 500_000_000
    overlap_comm: Optional[bool] = True
    reduce_scatter: Optional[bool] = True
    reduce_bucket_size: Optional[Union[str, int]] = 500_000_000
    contiguous_gradients: Optional[bool] = True

@dataclass(kw_only=True)
class DsZero0Config(DsZeROConfig):
    """ZeRO Stage-0（等价于不启用 ZeRO，主要用于统一接口）。"""
    stage: int = field(default=0, init=False)

@dataclass(kw_only=True)
class DsZero1Config(DsZeROConfig):
    """ZeRO Stage-1：优化器状态切分，显存占用下降，通信/聚合开销略增。"""
    stage: int = field(default=1, init=False)


@dataclass(kw_only=True)
class DsZero2Config(DsZeROConfig):
    """
    ZeRO Stage-2：在 Stage-1 基础上，进一步切分梯度。
    - offload_optimizer/offload_param: 可选，将优化器状态/参数卸载到 CPU 以降低 GPU 显存（带来 PCIe 交换开销）。
    """
    stage: int = field(default=2, init=False)
    offload_optimizer: Optional[DsOffloadConfig] = None
    offload_param: Optional[DsOffloadConfig] = None


@dataclass(kw_only=True)
class DsZero3Config(DsZeROConfig):
    """
    ZeRO Stage-3：在 Stage-2 基础上进一步切分与按需加载参数（最省显存）。
    - sub_group_size: 参数分组大小上限。
    - stage3_*: 一系列与预取、参数持久化阈值、最大活动参数量/复用距离等相关的高级控制项。
    - stage3_gather_16bit_weights_on_model_save: 保存模型权重时是否聚合为 16bit 权重（便于下游加载）。
    - offload_optimizer/offload_param: 同 Stage-2，可选择卸载至 CPU。
    """
    stage: int = field(default=3, init=False)
    sub_group_size: Optional[int] = 1_000_000_000
    stage3_prefetch_bucket_size: Optional[Union[str, int]] = 'auto'
    stage3_param_persistence_threshold: Optional[Union[str, int]] = 'auto'
    stage3_max_live_parameters: Optional[int] = 1_000_000_000
    stage3_max_reuse_distance: Optional[int] = 1_000_000_000
    stage3_gather_16bit_weights_on_model_save: Optional[bool] = True
    offload_optimizer: Optional[DsOffloadConfig] = None
    offload_param: Optional[DsOffloadConfig] = None


@dataclass(kw_only=True)
class DsFp16Config:
    """
    FP16（半精度）训练配置。
    - enabled: 是否启用（可为 'auto' 自动选择）。
    - loss_scale / loss_scale_window / initial_scale_power / hysteresis / min_loss_scale: 混合精度相关的损失缩放参数。
    - fp16_opt_level: Apex 风格的优化等级，'O2' 常用于权重保持 FP32、计算/优化部分使用 FP16 的策略。
    """
    enabled: Union[str, bool] = 'auto'
    loss_scale: int = 0
    loss_scale_window: int = 1000
    initial_scale_power: int = 16
    hysteresis: int = 2
    min_loss_scale: int = 1
    fp16_opt_level: Optional[str] = 'O2'


@dataclass(kw_only=True)
class DsBf16Config:
    """
    BF16（bfloat16）训练配置。
    - enabled: 是否启用。通常在 A100/H100 等支持良好的硬件上使用（默认 True）。
    """
    enabled: bool = True


@dataclass(kw_only=True)
class DsConfig:
    """
    DeepSpeed 训练总体配置聚合体。
    - zero_config: ZeRO 相关配置（默认 Zero-3）。
    - fp16_config / bf16_config: 混合精度与 bfloat16 配置（根据硬件与需求二选一或组合使用）。
    - gradient_clipping: 梯度裁剪阈值（防止梯度爆炸）。
    - activation_checkpointing: 激活检查点配置，降低峰值显存。
    """
    zero_config: Optional[DsZeROConfig] = field(default_factory=DsZero3Config)
    fp16_config: Optional[DsFp16Config] = field(default_factory=DsFp16Config)
    bf16_config: Optional[DsBf16Config] = field(default_factory=DsBf16Config)
    gradient_clipping: Optional[float] = 1.0
    activation_checkpointing: Optional[DsActivationCheckpointingConfig] = None


@dataclass(kw_only=True)
class DataLoaderConfig:
    """
    DataLoader 配置。
    - data_loader_pin_memory: 是否使用 pinned memory。
    - data_loader_num_workers: dataloader 工作线程数。
    - data_loader_shuffle: 是否对数据进行随机打乱。
    - data_loader_drop_last: 最后一个 batch 不满足 batch_size 时是否丢弃。
    """
    data_loader_pin_memory: bool = False
    data_loader_num_workers: int = 0
    data_loader_shuffle: bool = False
    data_loader_drop_last: bool = True


@dataclass(kw_only=True)
class OptimConfig:
    """
    优化与学习率配置。
    - optim_type: 优化器类型（'adam' 或 'lion' 等）。
    - enable_lr_scheduler: 是否启用 LR 调度器。
    - initial_lr: 初始/基础学习率（当不启用调度器时为恒定 LR）。
    - weight_decay: 权重衰减系数。
    - warmup_iters: 预热步数（与余弦退火等组合使用）。
    - max_lr/min_lr: 余弦退火的上限/下限。
    - cosine_annealing_period: 余弦退火的周期长度（步数）。
    - cosine_annealing_period_mul: 当使用 SGDR（周期复用）时的周期倍率。
    - lr_scheduler_type: 调度器类型（'none'、'warmup_cosine' 等），由工厂解析。
    - total_training_steps: 总训练步数（用于计算 LR 调度）。
    - wsd_decay_portion: WSD 调度器末段线性衰减的比例（默认 0.1）。
    """
    optim_type: str = 'adam' # or 'lion'
    enable_lr_scheduler: bool = False
    lr_scheduler_type: Optional[str] = None
    initial_lr: float
    weight_decay: float = 0.1
    warmup_iters: Optional[int] = None
    max_lr: Optional[float] = None
    min_lr: Optional[float] = None
    cosine_annealing_period: Optional[int] = None
    cosine_annealing_period_mul: int = 0
    total_training_steps: Optional[int] = None
    wsd_decay_portion: float = 0.1

@dataclass(kw_only=True)
class LossConfig:
    """
    损失项配置。
    - critical_tokens: 关键 token 列表，可在损失中给予更高权重。
    - critical_alpha: 关键 token 的损失权重缩放系数。
    - aux_loss_coef: 额外辅助损失（如 MoE 辅助损失）的系数；为 None 或 0.0 时不生效。
    """
    critical_tokens: Optional[List[int]] = None
    critical_alpha: float = 1.0
    aux_loss_coef: Optional[float] = 1.0


@dataclass(kw_only=True)
class DPOConfig:
    """
    DPO（Direct Preference Optimization）配置。
    - loss_beta: DPO 损失的温度/缩放系数（越大对 KL 项惩罚越强）。
    - loss_label_smoothing: 标签平滑系数。
    - loss_mode: 损失模式选择（'dpo'、'ipo'、'apo_zero'、'apo_down'）。
      约束：仅支持上述四种；除 'ipo' 外，其余均可与 rDPO（rdpo_delta）叠加；cDPO（cdpo_alpha）可与所有模式叠加。
    - nll_loss_coef: NLL 辅助项的权重系数（可选）。
    - cdpo_alpha: Conservative DPO正则化强度（0表示不启用）。
    - rdpo_delta: Robust DPO Huber损失阈值（0表示不启用）。
    """
    loss_beta: float
    loss_label_smoothing: float = 0.0
    loss_mode: str = 'dpo'
    nll_loss_coef: Optional[float] = None
    cdpo_alpha: float = 0.0  # Conservative DPO正则化强度
    rdpo_delta: float = 0.0  # Robust DPO Huber损失阈值


@dataclass(kw_only=True)
class GRPOConfig:
    """
    GRPO（Group Relative Policy Optimization）/BNPO/DR-GRPO 相关配置。
    - grpo_steps: 每个迭代的 GRPO 步数（on-policy 更新次数）。
    - group_size: 每组对比/归一化的样本数。
    - mixup_alpha: MixUp 的 alpha 系数（数据增强）。
    - loss_beta: 额外 KL 或正则项的系数（如 0.04）。
    - loss_clip_eps / loss_clip_eps_high: PPO 风格裁剪阈值下/上限。
    - loss_delta: 可选的阈值项，例如 reward 或 advantage 的平移/约束。
    - loss_importance_sampling_level: 重要性采样级别（'seq' 或 'token'）。
    - loss_type: 算法类型标记（'grpo' / 'bnpo' / 'dr_grpo'）。
    - gen_*: 生成时的解码参数（max_new_tokens/temperature/top-k/top-p/suppress_tokens）。
    """
    grpo_steps: int = 1
    group_size: int = 12
    mixup_alpha: float = 1.0
    loss_beta: float = 0.0 # or 0.04 for grpo
    loss_clip_eps: float = 3e-4
    loss_clip_eps_high: Optional[float] = 4e-4
    loss_delta: Optional[float] = None
    loss_importance_sampling_level: str = 'seq' # token or seq
    loss_type: str = 'grpo' # grpo or bnpo or dr_grpo
    # 目标 KL 早停：当近似 KL 超过该阈值时提前结束当前 batch 的后续 GRPO 步
    # 默认为 None，不启用早停；参考值可设为 0.01~0.02（SpinningUp 默认约 0.015）
    target_kl: Optional[float] = None
    gen_max_new_tokens: Optional[int] = None
    gen_temperature: Optional[float] = None
    gen_k: Optional[int] = None
    gen_p: Optional[float] = None
    gen_suppress_tokens: Optional[List[int]] = None


@dataclass(kw_only=True)
class EvalConfig:
    """
    配置说明：评测/生成时的解码与采样配置。
    - max_new_tokens: 生成的最大新 token 数。
    - temperature: 软化采样温度。
    - top_p/top_k: nucleus / top-k 采样阈值。
    """
    max_new_tokens: Optional[int] = None
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: Optional[int] = None


@dataclass(kw_only=True)
class TrainConfigBase:
    """
    训练配置基类，包含所有训练阶段共有的参数。
    - n_epochs: 训练 epochs。
    - batch_size: 每个 batch 的样本数。
    - model_config: 模型配置（LLM 或 VLM）。
    - file_dataset: 训练文件数据集。
    - data_loader_config: DataLoader 配置项。
    - image_tags_file_dataset: 训练 VLM 时，指定 image tags 文件数据集。
    - loss_config: 损失项配置。
    - optim_config: 优化器与学习率配置。
    - ds_config: DeepSpeed 配置聚合。
    - gradient_accumulation_steps: 梯度累积步数（至少为 1）。
    - eval_batch_interval: 每隔多少个 batch 进行一次模型 eval。
    - eval_config: 评测参数配置。
    - pixel_values_provider: 训练 VLM 时根据 image_tag 提供 pixel_values 的函数。
    - init_state_dict: 初始化权重（ckpt）。
    - freeze_llm_model: 是否冻结 LLM 参数（主要用于 VLM 训练）。
    """
    n_epochs: int
    batch_size: int
    model_config: Union[ModelConfig, VLMConfig]

    file_dataset: FileDataset
    data_loader_config: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    image_tags_file_dataset: Optional[FileDataset] = None

    loss_config: LossConfig = field(default_factory=LossConfig)
    optim_config: OptimConfig = field(default_factory=OptimConfig)

    ds_config: DsConfig = field(default_factory=DsConfig)

    gradient_accumulation_steps: int = 1
    eval_batch_interval: int = 100

    eval_config: EvalConfig = field(default_factory=EvalConfig)
    pixel_values_provider: Optional[Callable[[List[str]], torch.Tensor]] = None

    init_state_dict: Optional[Mapping[str, Any]] = None
    freeze_llm_model: bool = False


@dataclass(kw_only=True)
class SFTTrainConfig(TrainConfigBase):
    """
    SFT（Supervised Fine-Tuning）训练配置。
    - mask_prompt: 是否 mask 掉 prompt 部分（默认 True）。
    """
    mask_prompt: bool = True


@dataclass(kw_only=True)
class DPOTrainConfig(TrainConfigBase):
    """
    DPO（Direct Preference Optimization）训练配置。
    - mask_prompt: 是否 mask 掉 prompt 部分（默认 True）。
    - dpo_config: DPO 特定配置。
    """
    mask_prompt: bool = True
    dpo_config: DPOConfig


@dataclass(kw_only=True)
class GRPOTrainConfig(TrainConfigBase):
    """
    GRPO（Group Relative Policy Optimization）训练配置。
    - grpo_config: GRPO 特定配置。
    """
    grpo_config: GRPOConfig


@dataclass(kw_only=True)
class TrainConfig(SFTTrainConfig):
    """
    向后兼容的 TrainConfig 类，继承自 SFTTrainConfig。
    保持原有接口，同时支持 DPO 和 GRPO 配置。
    """
    dpo_config: Optional[DPOConfig] = None
    grpo_config: Optional[GRPOConfig] = None