import os
import torch
from .tokenizer import Tokenizer
from .log import log

# 轻量本地并行实现，仅用于聊天/推理模式，避免DeepSpeed/MPI
class LocalParallel:
    def __init__(self):
        # 设备优先级：CUDA > MPS > CPU
        if torch.cuda.is_available():
            self.device = 'cuda'
            self.device_type = 'cuda'
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = 'mps'
            self.device_type = 'mps'
        else:
            self.device = 'cpu'
            self.device_type = 'cpu'
        self.model = None
        self.raw_model = None

    def process(self, model, optimizer, kwargs=None, save_instance=True):
        if save_instance:
            self.model = model
            self.raw_model = model
        return model, optimizer

    @property
    def world_size(self):
        return 1

    @property
    def parallel_train(self):
        return False

    @property
    def is_main_process(self):
        return True

    def process_dataloader(self, dataset, data_loader_kwargs, sampler_kwargs=None):
        from torch.utils.data import DataLoader
        return DataLoader(dataset=dataset, **data_loader_kwargs)

    def on_epoch_start(self, epoch):
        pass

    def on_epoch_end(self, epoch):
        pass

    def synchronize(self):
        pass

    def destroy(self):
        pass

# Use lazy import to avoid circular dependency
def _get_parallel_types():
    from ..distributed.parallel import DsParallel
    return {
        'ds': DsParallel,
        'local': LocalParallel
    }

dtypes = {
    'float': torch.float,
    'float16': torch.float16,
    'float32': torch.float32,
    'float64': torch.float64
}

class TrainerTools:
    def __init__(self):
        # 仅在当前 Python 进程第一次实例化时执行初始化逻辑
        # 使用类属性 _first_init 作为“只初始化一次”的哨兵标记
        if not hasattr(TrainerTools, "_first_init"):
            TrainerTools._first_init = True

            # 创建并行后端实例（ds），来源于环境变量 PARALLEL_TYPE，默认 'ds'
            # 不同并行类型会决定 device/device_type/world_size 等训练上下文
            self.parallel = self._new_parallel()

            # 初始化分词器：
            # - TOKENIZERS_TYPE 环境变量（默认 'zh_llama'）决定分词器类型
            # - TOKEN_DIR 环境变量需指向分词器文件目录（如 ./tokens）
            self.tokenizer = Tokenizer(os.environ.get('TOKENIZERS_TYPE', 'zh_llama'))
            
            # AMP（自动混合精度）开关：
            # - DeepSpeed 通常自行管理精度/缩放，不需要额外的 AMP
            self.use_amp = False

            # 打印基础训练环境信息：world_size 与是否启用 AMP
            log(f'word_size={self.parallel.world_size}, use_amp={self.use_amp}, device_type={self.parallel.device_type}')

    def _new_parallel(self):
        # 读取并打印并行类型，聊天模式强制本地并行
        parallel_type = os.environ.get('PARALLEL_TYPE', 'ds')
        run_mode = os.environ.get('RUN_MODE', '')
        log(f'parallel_type={parallel_type}')
        if run_mode == 'chat':
            # 聊天/推理模式下使用本地并行，避免DeepSpeed/MPI依赖
            parallel_types = _get_parallel_types()
            return parallel_types['local']()

        # 验证并行类型必须是 ds
        if parallel_type != 'ds':
            raise RuntimeError(f"此项目仅支持 DeepSpeed 并行训练，不支持 '{parallel_type}'。请设置环境变量 PARALLEL_TYPE='ds'")

        parallel_types = _get_parallel_types()
        return parallel_types[parallel_type]()

    def __new__(cls, *args, **kwargs):
        # 单例模式入口：确保全进程只有一个 TrainerTools 实例
        # - 若 _instance 不存在，则创建一个并缓存
        # - 后续任意位置调用 TrainerTools() 都返回同一实例
        if not hasattr(TrainerTools, "_instance"):
            TrainerTools._instance = object.__new__(cls)

        return TrainerTools._instance