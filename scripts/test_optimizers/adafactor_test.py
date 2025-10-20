import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from transformers.optimization import Adafactor  # 从 Transformers 导入 Adafactor

# 定义简单 MLP 模型
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, 10)  # 输出层

    def forward(self, x):
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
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

# 初始化优化器（基于 Transformers 文档推荐，修正 relative_step）
optimizer = Adafactor(
    model.parameters(),
    lr=1e-3,  # 推荐 lr
    scale_parameter=True,  # 参数缩放
    relative_step=False,  # 修正：设为 False 以使用手动 lr
    warmup_init=False,  # 无预热
    eps=(1e-30, 1e-3),  # eps 元组
    clip_threshold=1.0,  # 更新裁剪阈值
    decay_rate=-0.8,  # 衰减率
    beta1=None,  # 无 beta1
    weight_decay=0.0
)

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
