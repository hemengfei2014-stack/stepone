import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from llm_trainer.optimization.optimizers import SophiaG  # 从本地 sophia.py 导入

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

# 初始化优化器（基于 README 示例）
optimizer = SophiaG(
    model.parameters(),
    lr=6e-4,  # 推荐 lr (类似于 AdamW，但可更大)
    betas=(0.965, 0.99),
    rho=0.01,  # Hessian 更新 rho
    weight_decay=0.1
)

# 损失函数
criterion = nn.CrossEntropyLoss()

# 训练循环（5 个 epoch 示例，k=10 更新 Hessian）
num_epochs = 5
k = 10  # 每 k 步更新 Hessian
iter_num = -1

for epoch in range(num_epochs):
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad(set_to_none=True)
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        iter_num += 1

        # 每 k 步更新 Hessian (基于 README)
        if iter_num % k == k - 1:
            # 额外 forward (无 target)
            logits = model(data)  # 修正：直接赋值 logits
            # 采样 y_sample
            samp_dist = torch.distributions.Categorical(logits=logits)
            y_sample = samp_dist.sample()
            # 计算 sampled loss
            loss_sampled = F.cross_entropy(logits.view(-1, logits.size(-1)), y_sample.view(-1))
            optimizer.zero_grad(set_to_none=True)
            loss_sampled.backward()
            optimizer.update_hessian()
            optimizer.zero_grad(set_to_none=True)

        if batch_idx % 100 == 0:
            print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}')
    avg_loss = total_loss / len(train_loader)
    print(f'Epoch {epoch+1} 平均损失: {avg_loss:.4f}')

print('训练完成！')
