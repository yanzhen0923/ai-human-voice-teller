import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np

# 1. 定义数据集
class SimpleAudioDataset(Dataset):
    def __init__(self, num_samples=1000, feature_shape=(1, 40, 67)):
        self.features = np.random.randn(num_samples, *feature_shape).astype(np.float32)
        self.labels = np.random.randint(0, 2, size=num_samples).astype(np.int64)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
    
    def __len__(self):
        return len(self.features)

# 2. 定义模型
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc = nn.Linear(16 * 20 * 33, 2)  # 适配特征维度
    
    def forward(self, x):
        x = self.pool(torch.relu(self.conv(x)))
        x = x.view(-1, 16 * 20 * 33)  # 展平
        x = self.fc(x)
        return x

# 3. 定义训练一个epoch的函数
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    
    for batch_idx, (inputs, labels) in enumerate(dataloader):
        # 加载数据到设备
        inputs = inputs.to(device)
        labels = labels.to(device)
        
        # 清空梯度
        optimizer.zero_grad()
        
        # 前向传播
        outputs = model(inputs)
        
        # 计算损失
        loss = criterion(outputs, labels)
        
        # 反向传播
        loss.backward()
        
        # 更新参数
        optimizer.step()
        
        # 记录指标
        total_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total_correct += (predicted == labels).sum().item()
        total_samples += inputs.size(0)
        
        # 打印batch进度
        if (batch_idx + 1) % 5 == 0:
            batch_acc = (predicted == labels).sum().item() / inputs.size(0)
            print(f"Batch {batch_idx+1}/{len(dataloader)} | Loss: {loss.item():.4f} | Batch Acc: {batch_acc:.2f}")
    
    # 计算epoch指标
    epoch_loss = total_loss / total_samples
    epoch_acc = total_correct / total_samples
    print(f"\nEpoch Summary | Avg Loss: {epoch_loss:.4f} | Epoch Acc: {epoch_acc:.2f}\n")
    return epoch_loss, epoch_acc

# 4. 执行入口（关键：必须添加，否则脚本运行后无动作）
if __name__ == "__main__":
    # 初始化数据集和DataLoader
    train_dataset = SimpleAudioDataset(num_samples=1000)
    batch_size = 32
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2
    )
    
    # 初始化模型、损失函数、优化器
    model = SimpleCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 选择设备（GPU/CPU）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"使用设备: {device}")
    
    # 调用训练函数（运行一个epoch）
    train_one_epoch(model, train_dataloader, criterion, optimizer, device)