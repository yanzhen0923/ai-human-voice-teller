import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

def generate_synthetic_data(total_samples=50, seed=42):
    """生成22维人造特征（机器/人类各25条）"""
    np.random.seed(seed)
    half_samples = total_samples // 2
    
    # 机器声音特征（22维）
    mfcc_machine = np.random.normal(loc=0.5, scale=0.2, size=(half_samples, 13))
    base_machine = np.column_stack([
        np.random.normal(0.3, 0.05, half_samples),  # ZCR
        np.random.normal(0.4, 0.08, half_samples),  # Energy
        np.random.normal(0.6, 0.06, half_samples),  # 频谱质心
        np.random.normal(0.5, 0.07, half_samples)   # 频谱带宽
    ])
    pause_machine = np.column_stack([
        np.random.normal(1.2, 0.1, half_samples),   # 说话时长
        np.random.normal(0.3, 0.05, half_samples),  # 停顿时长
        np.random.normal(0.4, 0.04, half_samples),  # 停顿频率
        np.random.normal(0.1, 0.03, half_samples),  # 停顿标准差
        np.random.normal(0.8, 0.06, half_samples)   # 切换比
    ])
    features_machine = np.column_stack([mfcc_machine, base_machine, pause_machine])
    labels_machine = np.zeros(half_samples, dtype=np.int64)
    
    # 人类声音特征（22维）
    mfcc_human = np.random.normal(loc=0.5, scale=0.5, size=(half_samples, 13))
    base_human = np.column_stack([
        np.random.normal(0.3, 0.15, half_samples),  # ZCR
        np.random.normal(0.4, 0.2, half_samples),   # Energy
        np.random.normal(0.6, 0.18, half_samples),  # 频谱质心
        np.random.normal(0.5, 0.2, half_samples)    # 频谱带宽
    ])
    pause_human = np.column_stack([
        np.random.normal(1.2, 0.3, half_samples),   # 说话时长
        np.random.normal(0.3, 0.15, half_samples),  # 停顿时长
        np.random.normal(0.4, 0.15, half_samples),  # 停顿频率
        np.random.normal(0.3, 0.1, half_samples),   # 停顿标准差
        np.random.normal(0.8, 0.2, half_samples)    # 切换比
    ])
    features_human = np.column_stack([mfcc_human, base_human, pause_human])
    labels_human = np.ones(half_samples, dtype=np.int64)
    
    # 合并并打乱
    features = np.vstack([features_machine, features_human])
    labels = np.hstack([labels_machine, labels_human])
    shuffle_idx = np.random.permutation(total_samples)
    features = features[shuffle_idx]
    labels = labels[shuffle_idx]
    
    assert features.shape[1] == 22, f"特征维度错误：实际{features.shape[1]}维（应为22维）"
    return features.astype(np.float32), labels


class SyntheticVoiceDataset(Dataset):
    def __init__(self, features, labels, scaler=None, is_train=True):
        self.features = features
        self.labels = labels
        self.scaler = scaler
        self.is_train = is_train
        
        if self.is_train:
            self.scaler = StandardScaler()
            self.features = self.scaler.fit_transform(self.features)
        else:
            self.features = self.scaler.transform(self.features)

    def __getitem__(self, idx):
        return torch.tensor(self.features[idx]), torch.tensor(self.labels[idx], dtype=torch.long)

    def __len__(self):
        return len(self.labels)


class VoiceClassificationModel(nn.Module):
    def __init__(self, input_dim=22):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.fc(x)


def test_single_epoch():
    # 1. 生成数据
    features, labels = generate_synthetic_data(total_samples=50)
    train_size = int(len(features) * 0.8)
    train_feats, val_feats = features[:train_size], features[train_size:]
    train_labels, val_labels = labels[:train_size], labels[train_size:]
    
    # 2. 初始化数据集
    train_dataset = SyntheticVoiceDataset(train_feats, train_labels, is_train=True)
    val_dataset = SyntheticVoiceDataset(val_feats, val_labels, scaler=train_dataset.scaler, is_train=False)
    
    # 3. 数据加载器
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False, num_workers=0)
    
    # 4. 模型与优化器
    device = torch.device("cpu")
    model = VoiceClassificationModel(input_dim=22).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    
    # 5. 仅运行一轮epoch
    print("开始第一轮epoch检验...")
    print("-"*50)
    
    # 训练阶段（第一轮）
    model.train()
    train_loss = 0.0
    train_preds, train_true = [], []
    for batch_x, batch_y in train_loader:
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)
        optimizer.zero_grad()
        
        # 前向传播
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        
        # 反向传播+更新
        loss.backward()
        optimizer.step()
        
        # 记录
        train_loss += loss.item() * batch_x.size(0)
        train_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
        train_true.extend(batch_y.cpu().numpy())
    
    # 验证阶段（第一轮）
    model.eval()
    val_loss = 0.0
    val_preds, val_true = [], []
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            
            val_loss += loss.item() * batch_x.size(0)
            val_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            val_true.extend(batch_y.cpu().numpy())
    
    # 输出第一轮结果（检验框架是否正常）
    train_avg_loss = train_loss / len(train_true)
    val_avg_loss = val_loss / len(val_true)
    train_acc = accuracy_score(train_true, train_preds)
    val_acc = accuracy_score(val_true, val_preds)
    
    print("第一轮epoch结果：")
    print(f"训练集：Loss={train_avg_loss:.4f} | 准确率={train_acc:.4f}")
    print(f"验证集：Loss={val_avg_loss:.4f} | 准确率={val_acc:.4f}")
    print("-"*50)
    print("框架检验完成（若有输出且无报错，说明流程正常）")


if __name__ == "__main__":
    test_single_epoch()