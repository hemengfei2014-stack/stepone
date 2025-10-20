# 数据文件数据源定义与估算工具
# - 提供 FileDataset 抽象接口：返回数据文件路径，便于上层 DataLoader 构建具体样本 Dataset
# - 内置多种 FileDatasetBase 子类：覆盖 pretrain/sft/dpo/grpo 等常见阶段的数据文件清单

import os
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

# 兼容旧用法：从模块化配置读取 data_root_dir
from config import DATA_CONFIG

data_root_dir: str = DATA_CONFIG.get('data_root_dir') or ''


class FileDataset(ABC):
    """
    文件列表数据集接口：
    - __len__：返回文件数量
    - __getitem__：返回索引位置的文件绝对路径
    上层会将其组合进更具体的样本级 Dataset（如 TextDataset、LineByLineTextDataset 等）。
    """
    @abstractmethod
    def __len__(self) -> int: ...

    @abstractmethod
    def __getitem__(self, idx) -> str: ...


class FileDatasetBase(FileDataset):
    """
    基类：封装常见的文件列表数据集。
    - file_names: 相对 data_root_dir 的文件名列表。
    - __getitem__：在"预下载模式"下仅返回文件路径，不做下载/删除/预取操作；如文件缺失会抛出异常提醒先预下载。
    - 如需在线下载/预取，可参考下方已给出的注释实现，按需开启。
    """

    def __init__(self, file_names: list):
        self.file_names = file_names

    def __len__(self) -> int:
        return len(self.file_names)

    # 预先下载好了所有文件, 所以这个函数简单处理下
    def __getitem__(self, idx) -> str:
        file_path = f"{data_root_dir}{self.file_names[idx]}"

        # 预下载模式：不进行下载/删除/预取；若缺失则直接报错，提示先预下载
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"数据文件不存在: {file_path}。请先进行预下载。"
            )

        return file_path


class PretrainStage0FileDataset(FileDatasetBase):
    """预训练阶段 Stage-0 的文件清单数据集。"""
    def __init__(self):
        super().__init__([
            'mobvoi_seq_monkey_short_0.pkl',
            'mobvoi_seq_monkey_short_1.pkl',
            'mobvoi_seq_monkey_short_2.pkl',
            'mobvoi_seq_monkey_short_3.pkl',
            'mobvoi_seq_monkey_short_4.pkl',
            'mobvoi_seq_monkey_short_5.pkl',
            'mobvoi_seq_monkey_short_6.pkl',
            'mobvoi_seq_monkey_short_7.pkl',
            'mobvoi_seq_monkey_short_8.pkl',
            'wikipedia.pkl',
        ])


class PretrainStage1FileDataset(FileDatasetBase):
    """预训练阶段 Stage-1 的文件清单数据集。"""
    def __init__(self):
        super().__init__([
            'mobvoi_seq_monkey_long_0.pkl',
            'mobvoi_seq_monkey_long_1.pkl'
        ])


class COTFileDataset(FileDatasetBase):
    """SFT 阶段（COT 数据）的文件清单数据集。"""
    def __init__(self):
        super().__init__(['cot_sft.pkl'])


class GRPOFileDataset(FileDatasetBase):
    """GRPO 阶段的文件清单数据集。"""
    def __init__(self):
        super().__init__(['grpo.pkl'])


class MixFileDataset(FileDatasetBase):
    """混合 SFT 数据的文件清单数据集。"""
    def __init__(self):
        super().__init__(['mix_sft.pkl'])


class DPOFileDataset(FileDatasetBase):
    """DPO 阶段的文件清单数据集。"""
    def __init__(self):
        super().__init__(['dpo.pkl'])


class DistillFileDataset(FileDatasetBase):
    """蒸馏阶段的文件清单数据集。"""
    def __init__(self):
        super().__init__([
            'cot_sft.pkl',
            'mix_sft.pkl'
        ])
