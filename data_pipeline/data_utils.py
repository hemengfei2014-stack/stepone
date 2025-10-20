# 数据处理工具函数
# - 提供 estimate_data_size：给定 FileDataset 与任务类型，快速估算样本规模以便规划训练步数
# - 后续类似的数据处理工具函数也可以放在这个文件中

from .file_sources import FileDataset


def estimate_data_size(
        file_dataset: FileDataset,
        max_position_embeddings: int,
        type: str
) -> int:
    """
    估计数据集大小（预估训练迭代规模）。
    - 根据训练类型选择对应 Dataset 类并统计样本数量。
    - 支持 pretrain/sft/dpo/grpo。
    - 提示：预估值用于规划训练步数和日志/可视化配置，并非精确计数。
    """
    data_size = 0
    files_count = len(file_dataset)

    if type == 'sft':
        from data_pipeline.sample_datasets import LineByLineTextDataset
        for idx in range(files_count):
            dataset = LineByLineTextDataset(file_dataset[idx], max_position_embeddings)
            data_size += len(dataset)
    elif type == 'dpo':
        from data_pipeline.sample_datasets import DPODataset
        for idx in range(files_count):
            dataset = DPODataset(file_dataset[idx], max_position_embeddings)
            data_size += len(dataset)
    elif type == 'grpo':
        from data_pipeline.sample_datasets import GRPORolloutDataset
        for idx in range(files_count):
            dataset = GRPORolloutDataset(file_dataset[idx])
            data_size += len(dataset)
    else:
        from data_pipeline.sample_datasets import TextDataset
        for idx in range(files_count):
            dataset = TextDataset(
                file_dataset[idx],
                max_position_embeddings,
                max_position_embeddings
            )
            data_size += len(dataset)

    return data_size