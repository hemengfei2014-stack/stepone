import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from llm_trainer.optimization.optimizers import MuonWithAuxAdam  # 或单独使用 Muon + AdamW
import torch.distributed as dist  # 添加：分布式支持

# 定义简单 MLP 模型（模拟 body/head 分离）
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(  # 隐藏层
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 64)  # 最后一个隐藏层
        )
        self.head = nn.Linear(64, 10)  # 输出层

    def forward(self, x):
        x = x.view(-1, 784)
        x = self.body(x)
        x = self.head(x)
        return x

# 数据加载（MNIST）
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

# 模型实例化
model = SimpleMLP()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")  # 打印执行设备
model.to(device)

# 修正后的参数分组（基于 README 示例，避免重叠）
# 隐藏矩阵参数 (ndim >= 2): 用 Muon
hidden_matrix_params = [p for n, p in model.body.named_parameters() if p.ndim >= 2]
# 嵌入/头参数: 用 AdamW（包括 head.weight 和 head.bias）
head_params = [model.head.weight, model.head.bias]
# 标量参数（只 body 层的 ndim < 2，如 bias）: 用 AdamW
scalar_params = [p for p in model.body.parameters() if p.ndim < 2]

# 使用 MuonWithAuxAdam (单优化器管理)
param_groups = [
    dict(params=head_params, lr=0.001, betas=(0.8, 0.95), eps=1e-10, use_muon=False),
    dict(params=scalar_params, lr=0.001, betas=(0.8, 0.95), eps=1e-10, use_muon=False),
    dict(params=hidden_matrix_params, lr=0.001, momentum=0.95, use_muon=True)  # Muon 参数
]
optimizer = MuonWithAuxAdam(param_groups)

# 初始化分布式（单进程模式，兼容 Muon 的 dist 调用）
if not dist.is_initialized():
    dist.init_process_group(backend='gloo', init_method='tcp://127.0.0.1:29500', world_size=1, rank=0)
print(f"分布式初始化完成，world_size: {dist.get_world_size()}")  # 添加：确认分布式状态

# 损失函数
criterion = nn.CrossEntropyLoss()

# 训练循环（5 个 epoch 示例）
num_epochs = 5
for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        if batch_idx % 100 == 0:
            print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}')
    avg_loss = total_loss / len(train_loader)
    print(f'Epoch {epoch+1} 平均损失: {avg_loss:.4f}')

print('训练完成！')
