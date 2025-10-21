import torch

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